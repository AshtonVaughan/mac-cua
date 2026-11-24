#!/usr/bin/env python3
"""Local Studio UI + Token-Authenticated LAN HTTP/WebSocket JSON-RPC Bridge for mac-cua.

Zero external dependencies — bridges local browsers, remote LAN/Docker clients
(HTTP POST /api/rpc + RFC 6455 WebSocket /ws), MLX training/rollout, and the
natural-language Agent Loop directly to the resident Swift 6 `mac-cua-daemon`.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

UI_DIR = Path(__file__).resolve().parent
PROJ_DIR = UI_DIR.parent
VENV_PY = PROJ_DIR / ".venv" / "bin" / "python"
FRAME_PATH = Path("/tmp/mac-cua-studio-frame.png")
TRAIN_STATUS_PATH = Path("/tmp/mac-cua-train-status.json")
RUN_STATUS_PATH = Path("/tmp/mac-cua-run-status.json")
AGENT_STATUS_PATH = Path("/tmp/mac-cua-agent-status.json")
MODELS_OUT_DIR = Path(os.environ.get("MAC_CUA_MODELS_DIR", str(Path.home() / ".mac-cua" / "models")))
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

sys.path.insert(0, str(PROJ_DIR / "sdk" / "python"))
sys.path.insert(0, str(PROJ_DIR / "agent"))
from loop import discover_providers  # noqa: E402
from mac_cua import MacCUA, MacCUAError  # noqa: E402

HOST = os.environ.get("MAC_CUA_UI_HOST", "127.0.0.1")
PORT = int(os.environ.get("MAC_CUA_UI_PORT", "7788"))
BRIDGE_TOKEN = os.environ.get("MAC_CUA_BRIDGE_TOKEN", "").strip()

_lock = threading.Lock()
_client: MacCUA | None = None
_ml_lock = threading.Lock()
_train_proc: subprocess.Popen | None = None
_train_err: str = ""
_run_proc: subprocess.Popen | None = None
_run_err: str = ""
_agent_proc: subprocess.Popen | None = None
_agent_err: str = ""


def ml_python() -> str:
    return str(VENV_PY) if VENV_PY.is_file() else sys.executable


def get_client() -> MacCUA:
    global _client
    if _client is None:
        _client = MacCUA(auto_start=True)
    return _client


def rpc_call(method: str, params: dict | None = None) -> dict:
    with _lock:
        c = get_client()
        try:
            return c.rpc(method, params or {})
        except MacCUAError:
            c.close()
            c.ensure_daemon()
            return c.rpc(method, params or {})


def list_ml_models() -> list[dict]:
    if not MODELS_OUT_DIR.is_dir():
        return []
    out = []
    for entry in sorted(MODELS_OUT_DIR.iterdir(), reverse=True):
        if not entry.is_dir():
            continue
        cfg_p = entry / "config.json"
        if not cfg_p.is_file():
            continue
        try:
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        except Exception:
            continue
        met = {}
        met_p = entry / "metrics.json"
        if met_p.is_file():
            try:
                met = json.loads(met_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        out.append({
            "name": entry.name,
            "path": str(entry),
            "grid": f"{cfg.get('grid_cols', 24)}x{cfg.get('grid_rows', 14)}",
            "steps": cfg.get("num_steps", 0),
            "trained_at": cfg.get("trained_at", ""),
            "val_metrics": met.get("val_metrics", {}),
            "infer_p50_ms": met.get("infer_p50_ms"),
            "final_loss": met.get("final_loss"),
        })
    return out


# --- Pure-stdlib RFC 6455 WebSocket helpers ---

def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("WebSocket closed")
        buf.extend(chunk)
    return bytes(buf)


def ws_read_frame(conn: socket.socket) -> tuple[int, bytes]:
    hdr = _recv_exact(conn, 2)
    opcode = hdr[0] & 0x0F
    masked = (hdr[1] & 0x80) != 0
    length = hdr[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(conn, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(conn, 8))[0]
    mask = _recv_exact(conn, 4) if masked else b""
    payload = _recv_exact(conn, length) if length else b""
    if masked and payload:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return opcode, payload


def ws_send_frame(conn: socket.socket, payload: bytes, opcode: int = 0x1) -> None:
    hdr = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        hdr.append(n)
    elif n < 65536:
        hdr.append(126)
        hdr.extend(struct.pack("!H", n))
    else:
        hdr.append(127)
        hdr.extend(struct.pack("!Q", n))
    conn.sendall(bytes(hdr) + payload)


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _is_loopback(self) -> bool:
        ip = self.client_address[0] if self.client_address else ""
        return ip in ("127.0.0.1", "::1", "::ffff:127.0.0.1")

    def _check_auth(self, parsed) -> bool:
        # Require token when BRIDGE_TOKEN is configured or request comes from non-loopback LAN
        needs_auth = bool(BRIDGE_TOKEN) or (not self._is_loopback())
        if not needs_auth:
            return True
        if not BRIDGE_TOKEN:
            self._send_json({"error": "Remote access requires MAC_CUA_BRIDGE_TOKEN"}, status=403)
            return False
        auth = self.headers.get("Authorization", "")
        token = ""
        if auth.lower().startswith("bearer "):
            token = auth[7:].strip()
        else:
            qs = parse_qs(parsed.query)
            token = (qs.get("token") or [""])[0]
        if not token or not hmac.compare_digest(token, BRIDGE_TOKEN):
            self._send_json({"error": "Unauthorized: invalid or missing Bearer token"}, status=401)
            return False
        return True

    def _send_json(self, obj: dict, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _handle_websocket(self, parsed) -> None:
        if not self._check_auth(parsed):
            return
        ws_key = self.headers.get("Sec-WebSocket-Key", "").strip()
        if not ws_key:
            self.send_error(HTTPStatus.BAD_REQUEST, "Missing Sec-WebSocket-Key")
            return
        accept = base64.b64encode(hashlib.sha1((ws_key + WS_GUID).encode("ascii")).digest()).decode("ascii")
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()

        conn = self.connection
        conn.settimeout(None)
        try:
            while True:
                opcode, payload = ws_read_frame(conn)
                if opcode == 0x8:  # Close
                    ws_send_frame(conn, b"", opcode=0x8)
                    break
                if opcode == 0x9:  # Ping -> Pong
                    ws_send_frame(conn, payload, opcode=0xA)
                    continue
                if opcode != 0x1:
                    continue
                req_id = None
                try:
                    msg = json.loads(payload.decode("utf-8"))
                    req_id = msg.get("id")
                    method = str(msg.get("method") or "")
                    params = msg.get("params") or {}
                    if not method or method == "shutdown":
                        raise ValueError("Invalid or disallowed RPC method")
                    res = rpc_call(method, params)
                    resp = {"jsonrpc": "2.0", "id": req_id, "result": res}
                except Exception as exc:
                    resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": str(exc)}}
                ws_send_frame(conn, json.dumps(resp).encode("utf-8"), opcode=0x1)
        except (EOFError, OSError):
            pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)

        # RFC 6455 WebSocket JSON-RPC Bridge (/ws)
        if parsed.path == "/ws" and self.headers.get("Upgrade", "").lower() == "websocket":
            self._handle_websocket(parsed)
            return

        if parsed.path in ("/", "/index.html"):
            if not self._is_loopback() and not self._check_auth(parsed):
                return
            html = (UI_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html)
            return

        if not self._check_auth(parsed):
            return

        if parsed.path == "/api/frame":
            if not FRAME_PATH.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "No frame captured yet")
                return
            data = FRAME_PATH.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if parsed.path == "/api/status":
            try:
                self._send_json(rpc_call("status"))
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return

        if parsed.path == "/api/bridge":
            self._send_json({
                "host": HOST,
                "port": PORT,
                "lan_enabled": HOST not in ("127.0.0.1", "localhost"),
                "auth_required": bool(BRIDGE_TOKEN) or HOST not in ("127.0.0.1", "localhost"),
                "ws_url": f"ws://{HOST}:{PORT}/ws",
                "http_rpc_url": f"http://{HOST}:{PORT}/api/rpc",
            })
            return

        if parsed.path == "/api/apps":
            try:
                self._send_json(rpc_call("apps"))
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/agent/providers":
            self._send_json(discover_providers())
            return

        if parsed.path == "/api/agent/status":
            with _ml_lock:
                running = _agent_proc is not None and _agent_proc.poll() is None
                err = _agent_err
            data = {"running": running, "error": err, "trace": []}
            if AGENT_STATUS_PATH.is_file():
                try:
                    data.update(json.loads(AGENT_STATUS_PATH.read_text(encoding="utf-8")))
                    data["running"] = running
                    if err:
                        data["error"] = err
                except Exception:
                    pass
            self._send_json(data)
            return

        if parsed.path == "/api/ml/models":
            self._send_json({"models_dir": str(MODELS_OUT_DIR), "models": list_ml_models()})
            return

        if parsed.path == "/api/ml/train/status":
            with _ml_lock:
                running = _train_proc is not None and _train_proc.poll() is None
                err = _train_err
            data = {"running": running, "error": err}
            if TRAIN_STATUS_PATH.is_file():
                try:
                    data.update(json.loads(TRAIN_STATUS_PATH.read_text(encoding="utf-8")))
                    data["running"] = running
                    if err:
                        data["error"] = err
                except Exception:
                    pass
            self._send_json(data)
            return

        if parsed.path == "/api/ml/run/status":
            with _ml_lock:
                running = _run_proc is not None and _run_proc.poll() is None
                err = _run_err
            data = {"running": running, "error": err}
            if RUN_STATUS_PATH.is_file():
                try:
                    data.update(json.loads(RUN_STATUS_PATH.read_text(encoding="utf-8")))
                    data["running"] = running
                    if err:
                        data["error"] = err
                except Exception:
                    pass
            self._send_json(data)
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._check_auth(parsed):
            return
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json({"error": f"Invalid JSON: {e}"}, status=400)
            return

        if parsed.path == "/api/observe":
            try:
                params = dict(body)
                params["save_screenshot"] = str(FRAME_PATH)
                t0 = time.perf_counter()
                res = rpc_call("observe", params)
                res["api_roundtrip_ms"] = round((time.perf_counter() - t0) * 1000, 1)
                res["frame_url"] = f"/api/frame?t={int(time.time() * 1000)}"
                if params.get("include_embeddings") and isinstance(res.get("state_embedding"), list):
                    emb = res["state_embedding"]
                    res["state_embedding_dim"] = len(emb)
                    res["state_embedding_preview"] = [round(x, 4) for x in emb[:16]]
                    del res["state_embedding"]
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": str(e)}, status=500)
            return

        if parsed.path == "/api/agent/run":
            global _agent_proc, _agent_err
            with _ml_lock:
                if _agent_proc is not None and _agent_proc.poll() is None:
                    self._send_json({"ok": False, "error": "Agent task already running"}, status=409)
                    return
                goal = str(body.get("goal") or "").strip()
                if not goal:
                    self._send_json({"ok": False, "error": "Goal cannot be empty"}, status=400)
                    return
                provider = str(body.get("provider") or "auto")
                model = str(body.get("model") or "").strip()
                mode = str(body.get("mode") or "fast")
                max_steps = int(body.get("max_steps") or 12)
                timeout_s = float(body.get("timeout_s") or 300)
                vision = bool(body.get("vision", False))
                record = bool(body.get("record", False))
                base_url = str(body.get("base_url") or "").strip()
                api_key = str(body.get("api_key") or "").strip()
                cmd = [
                    sys.executable, str(PROJ_DIR / "agent" / "loop.py"),
                    goal, "--provider", provider, "--mode", mode,
                    "--max-steps", str(max_steps), "--status-file", str(AGENT_STATUS_PATH),
                    "--timeout", str(timeout_s), "--trace-file", "/tmp/mac-cua-agent-trace.json",
                ]
                if model:
                    cmd += ["--model", model]
                if vision:
                    cmd.append("--vision")
                if record:
                    cmd.append("--record")
                if base_url:
                    cmd += ["--base-url", base_url]
                env = dict(os.environ)
                if api_key:
                    key_env = {
                        "deepseek": "DEEPSEEK_API_KEY",
                        "gemini": "GEMINI_API_KEY",
                        "anthropic": "ANTHROPIC_API_KEY",
                        "openrouter": "OPENROUTER_API_KEY",
                        "openai": "OPENAI_API_KEY",
                    }.get(provider.lower())
                    if key_env:
                        env[key_env] = api_key
                AGENT_STATUS_PATH.write_text(json.dumps({"running": True, "goal": goal, "provider": provider, "model": model, "trace": []}), encoding="utf-8")
                _agent_err = ""
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
                _agent_proc = proc

                def _watch_agent(p: subprocess.Popen) -> None:
                    global _agent_err
                    _, stderr = p.communicate()
                    if p.returncode != 0 and p.returncode != -15:
                        with _ml_lock:
                            _agent_err = (stderr or f"exit {p.returncode}").strip()[-500:]

                threading.Thread(target=_watch_agent, args=(proc,), daemon=True).start()
            self._send_json({"ok": True, "started": True, "goal": goal})
            return

        if parsed.path == "/api/agent/stop":
            with _ml_lock:
                if _agent_proc is not None and _agent_proc.poll() is None:
                    # SIGTERM is handled gracefully by the pilot (it writes the
                    # recorded episode + status on the way out) — but only until
                    # the current step ends, so escalate to a hard kill after a
                    # grace window in case a provider call is hung.
                    _agent_proc.terminate()
                    def _hard_kill(p: subprocess.Popen) -> None:
                        try:
                            p.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            p.kill()
                    threading.Thread(target=_hard_kill, args=(_agent_proc,), daemon=True).start()
            self._send_json({"ok": True, "stopped": True})
            return

        if parsed.path == "/api/ml/train":
            global _train_proc, _train_err
            with _ml_lock:
                if _train_proc is not None and _train_proc.poll() is None:
                    self._send_json({"ok": False, "error": "Training already in progress"}, status=409)
                    return
                name = str(body.get("name") or "custom_policy").strip() or "custom_policy"
                task = str(body.get("task") or "").strip()
                epochs = int(body.get("epochs") or 80)
                lr = float(body.get("lr") or 0.002)
                cmd = [
                    ml_python(), str(PROJ_DIR / "ml" / "train.py"),
                    "--name", name, "--epochs", str(epochs), "--lr", str(lr),
                    "--status-file", str(TRAIN_STATUS_PATH),
                ]
                if task:
                    cmd += ["--task", task]
                TRAIN_STATUS_PATH.write_text(json.dumps({"running": True, "name": name, "progress": 0.0}), encoding="utf-8")
                _train_err = ""
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                _train_proc = proc

                def _watch_train(p: subprocess.Popen) -> None:
                    global _train_err
                    _, stderr = p.communicate()
                    if p.returncode != 0:
                        with _ml_lock:
                            _train_err = (stderr or f"exit {p.returncode}").strip()[-500:]

                threading.Thread(target=_watch_train, args=(proc,), daemon=True).start()
            self._send_json({"ok": True, "started": True, "name": name})
            return

        if parsed.path == "/api/ml/run":
            global _run_proc, _run_err
            with _ml_lock:
                if _run_proc is not None and _run_proc.poll() is None:
                    self._send_json({"ok": False, "error": "Policy runner already active"}, status=409)
                    return
                model_name = str(body.get("model") or "").strip()
                if not model_name:
                    self._send_json({"ok": False, "error": "Specify 'model' name"}, status=400)
                    return
                max_steps = int(body.get("max_steps") or 15)
                fps = float(body.get("fps") or 8.0)
                live = bool(body.get("live", False))
                cmd = [
                    ml_python(), str(PROJ_DIR / "ml" / "runner.py"),
                    "--model", model_name, "--max-steps", str(max_steps), "--fps", str(fps),
                    "--status-file", str(RUN_STATUS_PATH),
                ]
                if live:
                    cmd.append("--live")
                RUN_STATUS_PATH.write_text(json.dumps({"running": True, "model": model_name, "dry_run": not live, "trace": []}), encoding="utf-8")
                _run_err = ""
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                _run_proc = proc

                def _watch_run(p: subprocess.Popen) -> None:
                    global _run_err
                    _, stderr = p.communicate()
                    if p.returncode != 0 and p.returncode != -15:
                        with _ml_lock:
                            _run_err = (stderr or f"exit {p.returncode}").strip()[-500:]

                threading.Thread(target=_watch_run, args=(proc,), daemon=True).start()
            self._send_json({"ok": True, "started": True, "model": model_name, "live": live})
            return

        if parsed.path == "/api/ml/stop":
            with _ml_lock:
                if _run_proc is not None and _run_proc.poll() is None:
                    _run_proc.terminate()
            self._send_json({"ok": True, "stopped": True})
            return

        if parsed.path == "/api/rpc":
            method = body.get("method")
            params = body.get("params") or {}
            if not method or method == "shutdown":
                self._send_json({"error": "Invalid or disallowed RPC method"}, status=400)
                return
            try:
                t0 = time.perf_counter()
                res = rpc_call(method, params)
                self._send_json({"ok": True, "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1), "result": res})
            except Exception as e:
                self._send_json({"ok": False, "error": str(e)}, status=400)
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> int:
    global HOST, PORT, BRIDGE_TOKEN
    ap = argparse.ArgumentParser(description="mac-cua Studio UI & Authenticated LAN/WebSocket Bridge")
    ap.add_argument("--host", default=HOST)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--lan", action="store_true", help="Bind 0.0.0.0 with Bearer token auth for LAN/Docker clients")
    ap.add_argument("--token", default=BRIDGE_TOKEN, help="Bearer token (auto-generated when --lan is passed)")
    args = ap.parse_args()

    HOST = "0.0.0.0" if args.lan else args.host
    PORT = args.port
    BRIDGE_TOKEN = args.token.strip()
    if HOST not in ("127.0.0.1", "localhost") and not BRIDGE_TOKEN:
        BRIDGE_TOKEN = secrets.token_urlsafe(24)

    get_client()
    srv = ThreadingHTTPServer((HOST, PORT), StudioHandler)
    print(f"mac-cua Studio & Bridge running at http://{HOST}:{PORT} (WebSocket: ws://{HOST}:{PORT}/ws)", flush=True)
    if BRIDGE_TOKEN:
        print(f"Bearer auth enabled (MAC_CUA_BRIDGE_TOKEN={BRIDGE_TOKEN})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
