"""Zero-dependency Python SDK for mac-cua (Apple Silicon ANE-Fuse Computer Use).

Connects over Unix domain socket to the resident Swift 6 `mac-cua-daemon`
(<0.5ms IPC, ~52ms steady-state 4K observation, <5ms live mouse/keyboard actuation).

Usage:
    from mac_cua import MacCUA

    with MacCUA() as mac:
        obs = mac.observe(mode="fast")                    # compact scene graph for agents
        ml_obs = mac.observe(include_embeddings=True)     # 768-d SigLIP2 vectors for ML/MLX
        mac.click(ref="u5")                               # AXPress or CGEvent click
        mac.type("hello world", press_enter=True)         # live hardware keycode typing
        mac.drag(x1=100, y1=200, x2=500, y2=200)          # drag and drop
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_SOCKET = os.environ.get("MAC_CUA_SOCKET", "/tmp/mac-cua.sock")
DAEMON_BIN = Path(__file__).resolve().parent.parent.parent / "bin" / "mac-cua-daemon"


class MacCUAError(RuntimeError):
    pass


class MacCUA:
    def __init__(
        self,
        socket_path: str = DEFAULT_SOCKET,
        auto_start: bool = True,
        timeout: float = 30.0,
        *,
        url: str | None = None,
        token: str | None = None,
    ) -> None:
        self.socket_path = socket_path
        self.url = url.rstrip("/") if url else None
        self.token = token or os.environ.get("MAC_CUA_BRIDGE_TOKEN", "")
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._rfile = None
        self._seq = 0
        if auto_start and not self.url:
            self.ensure_daemon()

    def ensure_daemon(self, start_timeout: float = 45.0) -> None:
        if self._can_connect():
            return
        if not DAEMON_BIN.is_file():
            raise MacCUAError(f"mac-cua-daemon binary not found at {DAEMON_BIN}")
        env = dict(os.environ, MAC_CUA_SOCKET=self.socket_path)
        subprocess.Popen(
            [str(DAEMON_BIN), "--socket", self.socket_path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            env=env,
        )
        deadline = time.monotonic() + start_timeout
        while time.monotonic() < deadline:
            if self._can_connect():
                return
            time.sleep(0.05)
        raise MacCUAError(f"Timed out waiting for mac-cua-daemon on {self.socket_path}")

    def _can_connect(self) -> bool:
        if not os.path.exists(self.socket_path):
            return False
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(1.0)
        try:
            s.connect(self.socket_path)
            s.close()
            return True
        except OSError:
            return False

    def _connect(self) -> None:
        if self._sock is not None:
            return
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self.socket_path)
        self._sock = s
        self._rfile = s.makefile("r", encoding="utf-8", newline="\n")

    def close(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except Exception:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def __enter__(self) -> "MacCUA":
        if not self.url:
            self._connect()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.url:
            headers = {"Content-Type": "application/json"}
            if self.token:
                headers["Authorization"] = f"Bearer {self.token}"
            payload = json.dumps({"method": method, "params": params or {}}).encode("utf-8")
            req = urllib.request.Request(f"{self.url}/api/rpc", data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")
                raise MacCUAError(f"Bridge HTTP {exc.code} calling {method}: {err_txt}") from exc
            except OSError as exc:
                raise MacCUAError(f"Bridge network error calling {method}: {exc}") from exc
            if not data.get("ok"):
                raise MacCUAError(data.get("error", str(data)))
            return data.get("result", {})

        self._connect()
        assert self._sock is not None and self._rfile is not None
        self._seq += 1
        req = {"jsonrpc": "2.0", "id": self._seq, "method": method, "params": params or {}}
        payload = (json.dumps(req) + "\n").encode("utf-8")
        try:
            self._sock.sendall(payload)
            line = self._rfile.readline()
        except OSError as exc:
            self.close()
            raise MacCUAError(f"IPC error calling {method}: {exc}") from exc
        if not line:
            self.close()
            raise MacCUAError(f"Daemon closed connection on {method}")
        resp = json.loads(line)
        if "error" in resp and resp["error"]:
            raise MacCUAError(resp["error"].get("message", str(resp["error"])))
        return resp.get("result", {})

    # --- Perception ---

    def ping(self) -> dict[str, Any]:
        return self.rpc("ping")

    def status(self) -> dict[str, Any]:
        return self.rpc("status")

    def set_grid(
        self,
        *,
        cols: int | None = None,
        rows: int | None = None,
        micro_sub: int | None = None,
        preset: str | None = None,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {}
        if preset is not None:
            p["preset"] = preset
        if cols is not None:
            p["cols"] = cols
        if rows is not None:
            p["rows"] = rows
        if micro_sub is not None:
            p["micro_sub"] = micro_sub
        return self.rpc("set_grid", p)

    def set_display(self, display_index: int) -> dict[str, Any]:
        return self.rpc("set_display", {"display_index": display_index})

    def record_start(
        self,
        task: str = "demo",
        *,
        output_dir: str | None = None,
        include_images: bool = False,
        record_synthetic: bool = False,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {
            "task": task,
            "include_images": include_images,
            "record_synthetic": record_synthetic,
        }
        if output_dir is not None:
            p["output_dir"] = output_dir
        return self.rpc("record_start", p)

    def record_stop(self) -> dict[str, Any]:
        return self.rpc("record_stop")

    def record_status(self) -> dict[str, Any]:
        return self.rpc("record_status")

    def record_list(self, output_dir: str | None = None) -> dict[str, Any]:
        return self.rpc("record_list", {"output_dir": output_dir} if output_dir else {})

    def observe(
        self,
        *,
        mode: str = "fast",
        app: str | None = None,
        window_id: int | None = None,
        display_index: int | None = None,
        cell: str | None = None,
        grid_cols: int | None = None,
        grid_rows: int | None = None,
        micro_sub: int | None = None,
        grid_preset: str | None = None,
        classify_icons: bool = True,
        max_icons: int = 30,
        min_icon_prob: float = 0.28,
        include_embeddings: bool = False,
        include_grid_tensor: bool = False,
        include_state_hash: bool = True,
        save_screenshot: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "mode": mode,
            "classify_icons": classify_icons,
            "max_icons": max_icons,
            "min_icon_prob": min_icon_prob,
            "include_embeddings": include_embeddings,
            "include_grid_tensor": include_grid_tensor,
            "include_state_hash": include_state_hash,
        }
        if app is not None:
            params["app"] = app
        if window_id is not None:
            params["window_id"] = window_id
        if display_index is not None:
            params["display_index"] = display_index
        if cell is not None:
            params["cell"] = cell
        if grid_preset is not None:
            params["grid_preset"] = grid_preset
        if grid_cols is not None:
            params["grid_cols"] = grid_cols
        if grid_rows is not None:
            params["grid_rows"] = grid_rows
        if micro_sub is not None:
            params["micro_sub"] = micro_sub
        if save_screenshot is not None:
            params["save_screenshot"] = save_screenshot
        return self.rpc("observe", params)

    def apps(self, filter_text: str | None = None) -> dict[str, Any]:
        return self.rpc("apps", {"filter": filter_text} if filter_text else {})

    def focus(self, app: str, *, launch: bool = False) -> dict[str, Any]:
        return self.rpc("focus", {"app": app, "launch": launch})

    def screenshot(self, path: str | None = None, *, app: str | None = None, window_id: int | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {}
        if path:
            p["path"] = path
        if app:
            p["app"] = app
        if window_id is not None:
            p["window_id"] = window_id
        return self.rpc("screenshot", p)

    def wait_for_change(self, *, timeout_ms: int = 4000, poll_ms: int = 80, min_delta: float = 0.015, app: str | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {"timeout_ms": timeout_ms, "poll_ms": poll_ms, "min_delta": min_delta}
        if app:
            p["app"] = app
        return self.rpc("wait_for_change", p)

    def cancel(self) -> dict[str, Any]:
        """Cooperatively abort in-flight long ops (waits, batches, types,
        drags). Ops started after this call are unaffected — unlike the kill
        switch, this does not latch."""
        return self.rpc("cancel", {})

    # --- Mouse Actuation ---

    def move(
        self,
        *,
        ref: str | None = None,
        cell: str | None = None,
        cell_dx: float | None = None,
        cell_dy: float | None = None,
        x: float | None = None,
        y: float | None = None,
        smooth: bool = False,
        duration_ms: int = 180,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {"smooth": smooth, "duration_ms": duration_ms}
        if ref is not None:
            p["ref"] = ref
        if cell is not None:
            p["cell"] = cell
        if cell_dx is not None:
            p["cell_dx"] = cell_dx
        if cell_dy is not None:
            p["cell_dy"] = cell_dy
        if x is not None and y is not None:
            p["x"], p["y"] = x, y
        return self.rpc("move", p)

    def click(
        self,
        *,
        ref: str | None = None,
        cell: str | None = None,
        cell_dx: float | None = None,
        cell_dy: float | None = None,
        x: float | None = None,
        y: float | None = None,
        button: str = "left",
        clicks: int = 1,
        modifiers: list[str] | str | None = None,
        use_ax: bool = True,
        smooth: bool = False,
        duration_ms: int = 150,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {"button": button, "clicks": clicks, "use_ax": use_ax, "smooth": smooth, "duration_ms": duration_ms}
        if ref is not None:
            p["ref"] = ref
        if cell is not None:
            p["cell"] = cell
        if cell_dx is not None:
            p["cell_dx"] = cell_dx
        if cell_dy is not None:
            p["cell_dy"] = cell_dy
        if x is not None and y is not None:
            p["x"], p["y"] = x, y
        if modifiers is not None:
            p["modifiers"] = modifiers
        return self.rpc("click", p)

    def teach_icon(
        self,
        label: str,
        *,
        ref: str | None = None,
        cell: str | None = None,
        box: dict[str, float] | None = None,
        x: float | None = None,
        y: float | None = None,
        size: float = 40.0,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {"label": label}
        if ref is not None:
            p["ref"] = ref
        if cell is not None:
            p["cell"] = cell
        if box is not None:
            p["box"] = box
        if x is not None and y is not None:
            p["x"], p["y"], p["size"] = x, y, size
        return self.rpc("teach_icon", p)

    def list_custom_icons(self) -> dict[str, Any]:
        return self.rpc("list_custom_icons")

    def delete_custom_icon(self, *, id: str | None = None, label: str | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {}
        if id is not None:
            p["id"] = id
        if label is not None:
            p["label"] = label
        return self.rpc("delete_custom_icon", p)

    def click_and_verify(
        self,
        *,
        ref: str | None = None,
        cell: str | None = None,
        cell_dx: float | None = None,
        cell_dy: float | None = None,
        x: float | None = None,
        y: float | None = None,
        button: str = "left",
        clicks: int = 1,
        modifiers: list[str] | str | None = None,
        use_ax: bool = True,
        smooth: bool = False,
        duration_ms: int = 150,
        expect_delta: float = 0.008,
        settle_ms: int = 220,
        retry_micro_zoom: bool = True,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {
            "button": button, "clicks": clicks, "use_ax": use_ax, "smooth": smooth,
            "duration_ms": duration_ms, "expect_delta": expect_delta,
            "settle_ms": settle_ms, "retry_micro_zoom": retry_micro_zoom,
        }
        if ref is not None:
            p["ref"] = ref
        if cell is not None:
            p["cell"] = cell
        if cell_dx is not None:
            p["cell_dx"] = cell_dx
        if cell_dy is not None:
            p["cell_dy"] = cell_dy
        if x is not None and y is not None:
            p["x"], p["y"] = x, y
        if modifiers is not None:
            p["modifiers"] = modifiers
        return self.rpc("click_and_verify", p)

    def double_click(self, **kwargs: Any) -> dict[str, Any]:
        return self.click(clicks=2, use_ax=False, **kwargs)

    def right_click(self, **kwargs: Any) -> dict[str, Any]:
        return self.click(button="right", use_ax=False, **kwargs)

    def mouse_down(self, *, ref: str | None = None, x: float | None = None, y: float | None = None, button: str = "left") -> dict[str, Any]:
        p: dict[str, Any] = {"button": button}
        if ref is not None:
            p["ref"] = ref
        if x is not None and y is not None:
            p["x"], p["y"] = x, y
        return self.rpc("mouse_down", p)

    def mouse_up(self, *, ref: str | None = None, x: float | None = None, y: float | None = None, button: str = "left") -> dict[str, Any]:
        p: dict[str, Any] = {"button": button}
        if ref is not None:
            p["ref"] = ref
        if x is not None and y is not None:
            p["x"], p["y"] = x, y
        return self.rpc("mouse_up", p)

    def drag(
        self,
        *,
        from_ref: str | None = None,
        to_ref: str | None = None,
        from_cell: str | None = None,
        to_cell: str | None = None,
        x1: float | None = None,
        y1: float | None = None,
        x2: float | None = None,
        y2: float | None = None,
        button: str = "left",
        steps: int = 16,
        duration_ms: int = 200,
        verify: bool = False,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {"button": button, "steps": steps, "duration_ms": duration_ms, "verify": verify}
        if from_ref is not None:
            p["from_ref"] = from_ref
        if to_ref is not None:
            p["to_ref"] = to_ref
        if from_cell is not None:
            p["from_cell"] = from_cell
        if to_cell is not None:
            p["to_cell"] = to_cell
        if x1 is not None and y1 is not None:
            p["x1"], p["y1"] = x1, y1
        if x2 is not None and y2 is not None:
            p["x2"], p["y2"] = x2, y2
        return self.rpc("drag", p)

    def scroll(self, *, dx: int = 0, dy: int = -5, ref: str | None = None, x: float | None = None, y: float | None = None, unit: str = "line", verify: bool = False) -> dict[str, Any]:
        p: dict[str, Any] = {"dx": dx, "dy": dy, "unit": unit, "verify": verify}
        if ref is not None:
            p["ref"] = ref
        if x is not None and y is not None:
            p["x"], p["y"] = x, y
        return self.rpc("scroll", p)

    # --- Keyboard & OS ---

    def type(
        self,
        text: str,
        *,
        ref: str | None = None,
        cell: str | None = None,
        cell_dx: float | None = None,
        cell_dy: float | None = None,
        x: float | None = None,
        y: float | None = None,
        clear: bool = False,
        press_enter: bool = False,
        delay_ms: int = 6,
        jitter_ms: int = 0,
        use_ax: bool = True,
        verify: bool = False,
    ) -> dict[str, Any]:
        p: dict[str, Any] = {
            "text": text,
            "clear": clear,
            "press_enter": press_enter,
            "delay_ms": delay_ms,
            "jitter_ms": jitter_ms,
            "use_ax": use_ax,
            "verify": verify,
        }
        if ref is not None:
            p["ref"] = ref
        if cell is not None:
            p["cell"] = cell
        if cell_dx is not None:
            p["cell_dx"] = cell_dx
        if cell_dy is not None:
            p["cell_dy"] = cell_dy
        if x is not None and y is not None:
            p["x"], p["y"] = x, y
        return self.rpc("type", p)

    def key(self, combo: str, *, verify: bool = False) -> dict[str, Any]:
        return self.rpc("key", {"combo": combo, "verify": verify})

    def key_down(self, key: str, modifiers: list[str] | str | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {"key": key}
        if modifiers is not None:
            p["modifiers"] = modifiers
        return self.rpc("key_down", p)

    def key_up(self, key: str, modifiers: list[str] | str | None = None) -> dict[str, Any]:
        p: dict[str, Any] = {"key": key}
        if modifiers is not None:
            p["modifiers"] = modifiers
        return self.rpc("key_up", p)

    def clipboard_get(self) -> str:
        return str(self.rpc("clipboard", {"action": "get"}).get("text", ""))

    def clipboard_set(self, text: str) -> dict[str, Any]:
        return self.rpc("clipboard", {"action": "set", "text": text})

    def batch(self, actions: list[dict[str, Any]], *, stop_on_error: bool = True) -> dict[str, Any]:
        return self.rpc("batch", {"actions": actions, "stop_on_error": stop_on_error})

    def clear_cache(self) -> dict[str, Any]:
        return self.rpc("clear_cache")

    def trigger_kill_switch(self, reason: str = "manual SDK trigger") -> dict[str, Any]:
        return self.rpc("trigger_kill_switch", {"reason": reason})

    def reset_kill_switch(self) -> dict[str, Any]:
        return self.rpc("reset_kill_switch")

    def shutdown(self) -> dict[str, Any]:
        res = self.rpc("shutdown")
        self.close()
        return res
