#!/usr/bin/env python3
"""Universal Natural-Language Autonomous Agent Loop for mac-cua.

Zero external dependencies (pure Python stdlib). Drives macOS using mac-cua's
@uN scene graph + 24x14 symbolic grid + 5x5 micro-zoom + click_and_verify +
hardware kill switch, powered by any LLM/VLM provider:
  - deepseek    (official https://api.deepseek.com/v1, DEEPSEEK_API_KEY)
  - gemini      (GEMINI_API_KEY / GOOGLE_API_KEY)
  - anthropic   (ANTHROPIC_API_KEY)
  - openrouter  (OPENROUTER_API_KEY)
  - openai      (OPENAI_API_KEY or OpenAI-compatible --base-url)
  - ollama      (optional local http://127.0.0.1:11434)
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJ_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = Path.home() / ".mac-cua" / ".env"
sys.path.insert(0, str(PROJ_DIR / "sdk" / "python"))
from mac_cua import MacCUA, MacCUAError  # noqa: E402


def load_mac_cua_env() -> None:
    """Load ~/.mac-cua/.env into os.environ without overriding explicit env vars."""
    if not ENV_FILE.is_file():
        return
    try:
        for raw in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
    except Exception:
        pass


load_mac_cua_env()

SYSTEM_PROMPT = """You are an autonomous macOS Computer-Use pilot powered by mac-cua (Apple Silicon ANE-Fuse).
You receive the live desktop scene graph with:
- Elements addressed by compact refs `@u1..@uN`, source (`ax`/`ocr`/`icon`/`fused`), symbolic grid cell (`A1..X14` or zoomed micro-cell `M7.1..M7.25`), role, and label.
- `State Delta` tells you how much the screen changed since your previous observation — near 0 means your last action did nothing.
- If a visual icon or target is NOT listed in `@uN` elements, use `zoom_cell` on its enclosing coarse cell (e.g. `"M7"`) to get a native-4K 5x5 micro-grid (`M7.1..M7.25`), or click a cell directly.
- Never access password managers or Keychain.

How to pilot:
- Plan first, then execute. On your first response include "plan": ["sub-goal 1", "sub-goal 2", ...]; update it any step by emitting "plan" again.
- To open or switch to an app ALWAYS use the `focus` action with "launch": true — never Spotlight (cmd+space) or Dock searching; focus is instant and reliable, Spotlight regularly fails.
- Prefer keyboard shortcuts and AX refs over coordinate clicks — they are far more reliable. Batch obvious sequences with the `batch` action instead of one action per step.
- After every action check whether the next observation actually changed (new elements, different app, nonzero State Delta). If nothing changed twice, do NOT retry the same thing — try a different tactic: `zoom_cell` the target area, use keyboard navigation (tab/arrows/shortcuts), `focus` the app again, scroll, or click by cell instead of ref.
- If you are told you are STUCK, treat it as a hard signal: abandon the failed tactic entirely and use the suggested strategy or your own fundamentally different one.
- Before emitting `done`, verify the goal against the CURRENT observation (e.g. read a `value`, use `clipboard_get` after cmd+c). Your `done` is independently verified — claiming success without evidence wastes the whole run.

Respond with STRICTLY ONE valid JSON object (no markdown fences, no extra prose) using one of these actions:
- {"thought": "...", "plan": ["..."], "action": "focus", "app": "Calculator", "launch": true}
- {"thought": "...", "action": "click", "ref": "u12", "verify": true}
- {"thought": "...", "action": "click", "cell": "M7.13", "verify": true}
- {"thought": "...", "action": "zoom_cell", "cell": "M7"}
- {"thought": "...", "action": "type", "text": "hello", "ref": "u5", "clear": false, "press_enter": true}
- {"thought": "...", "action": "key", "combo": "cmd+c"}
- {"thought": "...", "action": "scroll", "dy": -5}
- {"thought": "...", "action": "drag", "from_cell": "C4", "to_cell": "J4"}
- {"thought": "...", "action": "note", "text": "important fact to remember"}  # persists across the whole task
- {"thought": "...", "action": "apps", "filter": "calc"}
- {"thought": "...", "action": "clipboard_get"}
- {"thought": "...", "action": "clipboard_set", "text": "hello"}
- {"thought": "...", "action": "batch", "actions": [{"op": "key", "combo": "escape"}, {"op": "type", "text": "7*6", "press_enter": true}]}
- {"thought": "...", "action": "wait", "ms": 400}
- {"thought": "...", "action": "wait_for_change", "timeout_ms": 4000, "min_delta": 0.015}
- {"thought": "...", "action": "wait_for", "text_gone": "loading", "timeout_ms": 8000}  # waits until a condition holds: ref_gone/ref_present/text/text_gone/app
- {"thought": "...", "action": "teach_icon", "label": "submit-btn", "ref": "u12"}
- {"thought": "...", "action": "done", "summary": "What was accomplished + evidence"}
"""

VERIFIER_PROMPT = """You are a strict completion verifier for a macOS Computer-Use agent.
Given the goal and the CURRENT desktop observation, decide whether the goal was ACTUALLY accomplished — not attempted, accomplished. Look for concrete evidence in element values, the frontmost app, the agent's recent actions, and the provided clipboard contents. If the goal is ambiguous or partially done, it is NOT complete.
Respond with STRICTLY ONE valid JSON object: {"complete": true} or {"complete": false, "reason": "one short sentence of what is missing"}"""

REFLECT_PROMPT = """You are the recovery coach for a macOS Computer-Use agent that is STUCK repeating failed tactics.
Given the goal, the recent trace, and the current observation, propose ONE fundamentally different strategy to make progress. Prefer keyboard shortcuts, menus, focus changes, zoom_cell, or app relaunch over repeating clicks. One or two sentences max, concrete and actionable.
Respond with STRICTLY ONE valid JSON object: {"strategy": "..."}"""


def signature_set(obs: dict[str, Any], max_elements: int = 40) -> set[str]:
    """Element fingerprint for stuck detection — normalized so minor OCR jitter
    doesn't masquerade as change."""
    elems = obs.get("elements") or []
    seen: set[str] = set()
    for e in elems[:max_elements]:
        lbl = re.sub(r"\s+", " ", str(e.get("label") or "")).strip().lower()
        seen.add(f"{e.get('source')}|{e.get('role')}|{e.get('cell')}|{lbl[:40]}|{str(e.get('value') or '')[:20]}")
    return seen


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def action_sig(act: dict[str, Any]) -> str:
    """Fingerprint of a chosen action for loop detection — same target + same
    action is a repeat regardless of the model's varying rationale."""
    t = str(act.get("action") or "").lower()
    tgt = (act.get("ref") or act.get("cell") or
           (f"{act.get('x')},{act.get('y')}" if act.get("x") is not None else "") or "")
    aux = (str(act.get("key") or "") or str(act.get("combo") or "") or
           str(act.get("text") or "")[:24] or str(act.get("dx") or "") +
           str(act.get("dy") or "") or str(act.get("condition") or ""))
    return f"{t}|{tgt}|{aux}"


def action_looping(sigs: list[str]) -> bool:
    """True when the pilot is mechanically repeating: the same action 4x in a
    row, or ≤2 distinct actions over the last 6 (an A→B→A oscillation)."""
    if len(sigs) >= 4 and len(set(sigs[-4:])) == 1:
        return True
    return len(sigs) >= 6 and len(set(sigs[-6:])) <= 2


def screen_unchanged(obs: dict[str, Any], prev_elems: set[str] | None, prev_app: str | None) -> bool:
    """Did the screen effectively not move since the previous observation?
    Prefers the daemon's SigLIP state_delta (<0.01 = identical); falls back to
    element-set Jaccard when the delta is saturated (models missing or huge change)."""
    if obs.get("app") != prev_app:
        return False
    d = obs.get("state_delta")
    if isinstance(d, (int, float)) and d < 0.9999:
        if d >= 0.01:
            return False
        # A low SigLIP delta alone is blind to small text edits (typing a
        # digit into Calculator barely moves pixels) — only call the screen
        # unchanged when the element signature also didn't move, or a
        # successful copy would masquerade as a dead end.
        if prev_elems is None:
            return False
        return jaccard(signature_set(obs), prev_elems) >= 0.90
    if prev_elems is None:
        return False
    return jaccard(signature_set(obs), prev_elems) >= 0.90


def result_indicates_change(res: Any) -> bool:
    """Did this action's own result report a screen change? When true, the next
    observation's state_delta ≈ 0 is expected (the daemon re-baselines after a
    verified click) and must NOT count as 'stuck'."""
    if not isinstance(res, dict):
        return False
    if res.get("verified") or res.get("ax_changed"):
        return True
    d = res.get("delta")
    if isinstance(d, (int, float)) and d >= 0.01:
        return True
    # 'launched' only means a launch was attempted (stays true on failure);
    # 'focused' is the real outcome.
    if res.get("focused"):
        return True
    rs = res.get("results")
    if isinstance(rs, list):
        return any(
            result_indicates_change(r.get("result") if isinstance(r, dict) else r)
            for r in rs
        )
    return False


def task_touched_clipboard(trace: list[dict[str, Any]], goal: str) -> bool:
    """Only send clipboard text to the cloud verifier when the AGENT actually
    used the clipboard — goal words alone don't count ('cut the video' is not a
    clipboard task), and on macOS only cmd+c/x/v copy (ctrl+c is terminal SIGINT).
    If the agent never copied, the verifier doesn't need the contents anyway."""
    combos = ("cmd+c", "cmd+v", "cmd+x")
    # Clipboard verbs at the START ("Copy", "Paste and Match Style") or a
    # click-to-X button ("Click to copy", "Tap to paste"). Substring words in
    # the middle belong to app/control names ("Shortcuts", "Final Cut Pro") and
    # trailing matches like "Save a Copy…" are not clipboard actions.
    label_re = re.compile(
        r"^\s*(copy|cut|paste)\b|^(click|tap|press|select|choose)( here)? to (copy|cut|paste)\b",
        re.IGNORECASE)
    click_ops = ("click", "click_cell", "click_and_verify")

    def norm_combo(v: Any) -> str:
        return str(v or "").lower().replace("command", "cmd")

    def is_clipboard_op(d: dict[str, Any]) -> bool:
        op = str(d.get("op") or d.get("action") or "")
        if op in ("clipboard_get", "clipboard_set", "clipboard"):
            return True
        return any(c in norm_combo(d.get("combo")) for c in combos)

    def click_labels(res: Any) -> list[str]:
        """Labels of elements the agent actually clicked — scoped to click
        results so unrelated listings (app/window names) can't match."""
        out: list[str] = []
        if isinstance(res, dict):
            if res.get("label"):  # plain click results carry the label at top level
                out.append(str(res["label"]))
            c = res.get("click")  # click_and_verify nests it under "click"
            if isinstance(c, dict) and c.get("label"):
                out.append(str(c["label"]))
            for r in res.get("results") or []:
                # Batch entries name their op — only clicks produce click labels.
                # (a batched teach_icon also returns 'label' and must not count.)
                if isinstance(r, dict) and str(r.get("op") or "").lower() in click_ops:
                    out.extend(click_labels(r.get("result")))
        return out

    for t in trace:
        act = t.get("action") or {}
        atype = str(act.get("action") or "").lower()
        if is_clipboard_op(act):
            return True
        for sub in act.get("actions") or []:
            if isinstance(sub, dict) and is_clipboard_op(sub):
                return True
        # Menu clicks like Edit > Copy surface in the result's click label —
        # only for click actions (teach_icon results carry 'label' too).
        if atype in click_ops or atype == "batch":
            if any(label_re.search(l) for l in click_labels(t.get("result"))):
                return True
    return False


def compact_trace(trace: list[dict[str, Any]], n: int = 6) -> str:
    lines = []
    for t in trace[-n:]:
        act = t.get("action") or {}
        res = t.get("result") or {}
        err = res.get("error") if isinstance(res, dict) else None
        status = f" error={str(err)[:80]}" if err else " ok"
        lines.append(
            f"  step {t.get('step')}: action={act.get('action')} "
            f"{json.dumps({k: v for k, v in act.items() if k in ('ref', 'cell', 'app', 'text', 'combo', 'actions')})[:120]}{status}"
        )
    return "\n".join(lines) if lines else "  (no steps yet)"



def discover_providers() -> dict[str, Any]:
    """Detect available cloud (preferred) & optional local LLM/VLM providers without leaking keys."""
    load_mac_cua_env()
    providers: list[dict[str, Any]] = []

    # 1. Official DeepSeek API (V4.1 Flash 1017 = deepseek-flash, V4 Pro = deepseek-v4-pro)
    has_ds = bool(os.environ.get("DEEPSEEK_API_KEY"))
    providers.append({
        "id": "deepseek",
        "label": "DeepSeek (Official API)",
        "ready": has_ds,
        "default_model": "deepseek-flash",
        "models": ["deepseek-flash", "deepseek-v4-pro"],
        "base_url": "https://api.deepseek.com/v1",
    })

    # 2. Google Gemini (Cloud — fast & vision-native)
    has_gem = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
    providers.append({
        "id": "gemini",
        "label": "Google Gemini (Cloud)",
        "ready": has_gem,
        "default_model": "gemini-2.5-flash",
        "models": ["gemini-2.5-flash", "gemini-2.5-pro"],
    })

    # 3. Anthropic Claude (Cloud)
    has_ant = bool(os.environ.get("ANTHROPIC_API_KEY"))
    providers.append({
        "id": "anthropic",
        "label": "Anthropic Claude (Cloud)",
        "ready": has_ant,
        "default_model": "claude-sonnet-4-5",
        "models": ["claude-sonnet-4-5", "claude-3-7-sonnet-latest"],
    })

    # 4. OpenRouter (Cloud multi-model router)
    has_or = bool(os.environ.get("OPENROUTER_API_KEY"))
    providers.append({
        "id": "openrouter",
        "label": "OpenRouter (Cloud)",
        "ready": has_or,
        "default_model": "google/gemini-2.5-flash",
        "models": [
            "google/gemini-2.5-flash",
            "anthropic/claude-sonnet-4",
            "openai/gpt-4.1-mini",
            "qwen/qwen2.5-vl-72b-instruct",
        ],
    })

    # 5. OpenAI / Compatible Cloud API
    has_oai = bool(os.environ.get("OPENAI_API_KEY"))
    providers.append({
        "id": "openai",
        "label": "OpenAI / Compat API",
        "ready": has_oai,
        "default_model": "gpt-4.1-mini",
        "models": ["gpt-4.1-mini", "gpt-4o"],
        "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
    })

    # 6. Optional Local Ollama
    ollama_models: list[str] = []
    ollama_url = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    try:
        req = urllib.request.Request(f"{ollama_url}/api/tags")
        with urllib.request.urlopen(req, timeout=0.8) as r:
            data = json.loads(r.read().decode("utf-8"))
            ollama_models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
    except Exception:
        pass
    providers.append({
        "id": "ollama",
        "label": "Ollama (Optional Local)",
        "ready": len(ollama_models) > 0,
        "default_model": ollama_models[0] if ollama_models else "qwen2.5-vl:7b",
        "models": ollama_models or ["qwen2.5-vl:7b"],
        "base_url": ollama_url,
    })

    # Always recommend cloud providers first (DeepSeek official API #1 when configured)
    cloud_order = ("deepseek", "gemini", "anthropic", "openrouter", "openai")
    recommended = next((pid for pid in cloud_order if any(p["id"] == pid and p["ready"] for p in providers)), "deepseek")
    return {"recommended": recommended, "providers": providers}


def format_scene_graph(obs: dict[str, Any], max_elements: int = 90) -> str:
    g = obs.get("grid") or {}
    b = obs.get("bounds") or {}
    zoom_note = f" | ZOOMED CELL {g['zoom_cell']} ({g.get('cols')}x{g.get('rows')} micro)" if g.get("zoom_cell") else ""
    lines = [
        f"Frontmost App: {obs.get('app', '')} ({obs.get('bundle_id', '')})",
        f"Bounds: {b.get('w', 0)}x{b.get('h', 0)} | Grid: {g.get('range', 'A1..X14')} ({g.get('cols')}x{g.get('rows')}){zoom_note}",
        f"Cursor: {obs.get('cursor')} | State Delta: {obs.get('state_delta')}",
        "Elements:",
    ]
    elems = obs.get("elements") or []
    # Prioritize interactive AX/icon/fused elements, then OCR
    priority = {"ax": 0, "icon": 1, "fused": 2, "ocr": 3}
    ranked = sorted(elems, key=lambda e: (priority.get(e.get("source", "ocr"), 4), -(e.get("conf", 0))))
    for e in ranked[:max_elements]:
        lbl = str(e.get("label") or "").replace("\n", " ")[:60]
        val = f" val={str(e['value'])[:24]!r}" if e.get("value") else ""
        lines.append(f"  @{e['ref']} [{e.get('source')}] [{e.get('cell', '')}] {e.get('role')} {lbl!r}{val}")
    if len(elems) > max_elements:
        lines.append(f"  ... ({len(elems) - max_elements} more elements omitted)")
    return "\n".join(lines)


def extract_json_action(raw: str) -> dict[str, Any]:
    text = raw.strip()
    # Strip <think>...</think> reasoning blocks (e.g. Qwen3 / DeepSeek-R1) and code fences
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # raw_decode at each '{' finds the first balanced top-level object — a greedy
    # r"\{.*\}" merges two adjacent objects and dies with "Extra data".
    dec = json.JSONDecoder()
    for m in re.finditer(r"\{", text):
        try:
            obj, _end = dec.raw_decode(text, m.start())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Model did not return valid JSON action: {raw[:240]}")


def _http_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float = 45.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        # Providers like Gemini put the credential in the URL (?key=...) —
        # never echo it into errors that reach traces, status files, or MCP callers.
        safe_url = re.sub(r"([?&](?:key|api_key|access_token|token)=)[^&\s]+", r"\1<redacted>", url)
        raise RuntimeError(f"HTTP {e.code} from {safe_url}: {err_body}") from e


def call_llm(
    *,
    provider: str,
    model: str,
    messages: list[dict[str, str]],
    image_b64: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    system_prompt: str | None = None,
) -> str:
    prov = provider.lower()
    sp = system_prompt or SYSTEM_PROMPT

    if prov == "ollama":
        url = (base_url or os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/") + "/api/chat"
        o_msgs: list[dict[str, Any]] = [{"role": "system", "content": sp}]
        for i, m in enumerate(messages):
            entry: dict[str, Any] = {"role": m["role"], "content": m["content"]}
            if image_b64 and i == len(messages) - 1 and m["role"] == "user":
                entry["images"] = [image_b64]
            o_msgs.append(entry)
        res = _http_json(
            url,
            {
                "model": model,
                "messages": o_msgs,
                "stream": False,
                "format": "json",
                "think": False,
                "options": {"temperature": 0.1, "num_ctx": 4096, "num_predict": 256},
            },
            {},
            timeout=120.0,
        )
        return str((res.get("message") or {}).get("content", ""))

    if prov in ("deepseek", "openrouter", "openai"):
        load_mac_cua_env()
        if prov == "deepseek":
            url = (base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")).rstrip("/") + "/chat/completions"
            key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
            headers = {"Authorization": f"Bearer {key}"}
            if not key:
                raise RuntimeError("DEEPSEEK_API_KEY is not set (add to ~/.mac-cua/.env or API Key field)")
        elif prov == "openrouter":
            url = (base_url or "https://openrouter.ai/api/v1").rstrip("/") + "/chat/completions"
            key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
            headers = {"Authorization": f"Bearer {key}", "HTTP-Referer": "https://mac-cua.local", "X-Title": "mac-cua Studio"}
            if not key:
                raise RuntimeError("OPENROUTER_API_KEY is not set")
        else:
            url = (base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/") + "/chat/completions"
            key = api_key or os.environ.get("OPENAI_API_KEY", "local")
            headers = {"Authorization": f"Bearer {key}"}
        c_msgs: list[dict[str, Any]] = [{"role": "system", "content": sp}]
        for i, m in enumerate(messages):
            if image_b64 and i == len(messages) - 1 and m["role"] == "user":
                c_msgs.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": m["content"]},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
                    ],
                })
            else:
                c_msgs.append({"role": m["role"], "content": m["content"]})
        payload: dict[str, Any] = {"model": model, "messages": c_msgs, "temperature": 0.1, "max_tokens": 1024}
        if prov == "deepseek":
            # Disable extended thinking tokens on deepseek-flash for sub-second GUI control latency
            payload["thinking"] = {"type": "disabled"}
        res = _http_json(url, payload, headers)
        return str(((res.get("choices") or [{}])[0].get("message") or {}).get("content", ""))

    if prov == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", "")
        if not key:
            raise RuntimeError("GEMINI_API_KEY (or GOOGLE_API_KEY) is not set")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        contents = []
        for i, m in enumerate(messages):
            role = "user" if m["role"] == "user" else "model"
            parts: list[dict[str, Any]] = [{"text": m["content"]}]
            if image_b64 and i == len(messages) - 1 and role == "user":
                parts.append({"inline_data": {"mime_type": "image/png", "data": image_b64}})
            contents.append({"role": role, "parts": parts})
        payload = {
            "system_instruction": {"parts": [{"text": sp}]},
            "contents": contents,
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        res = _http_json(url, payload, {})
        parts_out = (((res.get("candidates") or [{}])[0].get("content") or {}).get("parts") or [{}])
        return str(parts_out[0].get("text", ""))

    if prov == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        url = "https://api.anthropic.com/v1/messages"
        a_msgs = []
        for i, m in enumerate(messages):
            if image_b64 and i == len(messages) - 1 and m["role"] == "user":
                a_msgs.append({
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                        {"type": "text", "text": m["content"]},
                    ],
                })
            else:
                a_msgs.append({"role": m["role"], "content": m["content"]})
        res = _http_json(
            url,
            {"model": model, "max_tokens": 512, "system": sp, "messages": a_msgs},
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
        return "".join(b.get("text", "") for b in (res.get("content") or []) if b.get("type") == "text")

    raise ValueError(f"Unsupported provider: {provider}")


_MOD_ALIASES = {
    "cmd": "command", "command": "command",
    "opt": "option", "option": "option", "alt": "option",
    "ctrl": "control", "control": "control",
    "shift": "shift",
}


def _dataset_point(res: Any) -> tuple[float, float] | None:
    for src in (res,
                res.get("click") if isinstance(res, dict) else None,
                res.get("result") if isinstance(res, dict) else None):
        if isinstance(src, dict) and src.get("x") is not None and src.get("y") is not None:
            return float(src["x"]), float(src["y"])
    return None


def _result_ok(res: Any) -> bool:
    return not (isinstance(res, dict) and (res.get("error") or res.get("ok") is False))


# Action types that produce dataset labels in _to_dataset_actions — only
# these need a fresh per-op observation when recording a batch.
_RECORDABLE_OPS = {"click", "click_cell", "click_and_verify", "key", "type", "scroll"}


def _to_dataset_actions(act: dict[str, Any], exec_res: Any, obs: dict[str, Any],
                        atype: str) -> list[dict[str, Any]]:
    """Translate a pilot action into Shadow Recorder `action` dicts
    (ml/dataset.py ACTION_TYPES): click/right_click/double_click/scroll/key/done.
    Non-physical actions (apps/clipboard/focus/wait/teach_icon) and actions
    whose execution failed are dropped — a failed press must never become a
    training label."""
    bounds = obs.get("bounds") or {}
    bw = max(1.0, float(bounds.get("w") or 1))
    bh = max(1.0, float(bounds.get("h") or 1))
    bx = float(bounds.get("x") or 0)
    by = float(bounds.get("y") or 0)

    def norm(x: float, y: float) -> tuple[float, float]:
        return (round(min(0.9999, max(0.0, (x - bx) / bw)), 4),
                round(min(0.9999, max(0.0, (y - by) / bh)), 4))

    def ref_center() -> tuple[float, float] | None:
        want = str(act.get("ref") or "").lstrip("@")
        for e in (obs.get("elements") or []):
            if str(e.get("ref") or "").lstrip("@") == want:
                box = e.get("box") or {}
                return (float(box.get("cx", float(box.get("x", 0)) + float(box.get("w", 0)) / 2)),
                        float(box.get("cy", float(box.get("y", 0)) + float(box.get("h", 0)) / 2)))
        return None

    def act_point() -> tuple[float, float] | None:
        if act.get("x") is not None and act.get("y") is not None:
            return float(act["x"]), float(act["y"])
        return None

    def cell_point() -> tuple[float, float] | None:
        # Mirror daemon parseGridCellRect: "A1" or micro "M7.13" selects a
        # rect, then cell_dx/cell_dy offset inside it (default 0.5). Bad or
        # non-numeric offsets fall back like the daemon's NSNumber cast — they
        # must never raise and abort episode recording.
        cell = str(act.get("cell") or "").strip().upper()
        if not cell:
            return None
        parts = cell.split(".")
        if len(parts) not in (1, 2):
            return None
        main = parts[0]
        i = 0
        col = 0
        while i < len(main) and main[i].isalpha():
            col = col * 26 + (ord(main[i]) - ord("A") + 1)
            i += 1
        if i == 0 or i == len(main) or not main[i:].isdigit():
            return None
        row = int(main[i:])
        grid = obs.get("grid") or {}
        cols = max(1, int(grid.get("cols") or 24))
        rows = max(1, int(grid.get("rows") or 14))
        micro = max(1, int(grid.get("micro_sub") or 5))
        if col < 1 or col > cols or row < 1 or row > rows:
            return None
        rx = bx + (col - 1) * bw / cols
        ry = by + (row - 1) * bh / rows
        rw, rh = bw / cols, bh / rows
        if len(parts) == 2:
            try:
                sub = int(parts[1])
            except ValueError:
                return None
            if sub < 1 or sub > micro * micro:
                return None
            s_col, s_row = (sub - 1) % micro, (sub - 1) // micro
            rx += s_col * rw / micro
            ry += s_row * rh / micro
            rw /= micro
            rh /= micro

        def off(v: Any) -> float:
            # resolvePoint reads offsets via `as? NSNumber`: anything that is
            # not a JSON number (e.g. the string "25%") falls back to the
            # midpoint there, so the label must do the same. JSON booleans
            # bridge to NSNumber, and Python bool is an int subclass, so
            # isinstance(v, (int, float)) already handles both sides the same.
            if not isinstance(v, (int, float)):
                return 0.5
            return min(1.0, max(0.0, float(v)))

        dx, dy = off(act.get("cell_dx")), off(act.get("cell_dy"))
        return rx + dx * rw, ry + dy * rh

    if atype == "batch":
        results = (exec_res.get("results") or []) if isinstance(exec_res, dict) else []
        out: list[dict[str, Any]] = []
        for i, sub in enumerate(act.get("actions") or []):
            if not isinstance(sub, dict):
                continue
            res_i = results[i] if i < len(results) else {"error": "no batch result"}
            sub_t = str(sub.get("op") or sub.get("action") or "").lower()
            out.extend(_to_dataset_actions({**sub, "action": sub_t}, res_i, obs, sub_t))
        return out

    # A failed execution must never become a training label — including a
    # `done` smuggled inside a batch the daemon rejected.
    if not _result_ok(exec_res):
        return []

    if atype in ("click", "click_cell", "click_and_verify"):
        pt = _dataset_point(exec_res) or act_point() or ref_center() or cell_point()
        if pt is None:
            return []
        button = str(act.get("button") or "left").lower()
        clicks = int(act.get("clicks", 1) or 1)
        if button == "right":
            dtype = "right_click"
        elif clicks >= 2:
            dtype = "double_click"
        else:
            dtype = "click"
        nx, ny = norm(*pt)
        return [{"type": dtype, "norm_x": nx, "norm_y": ny, "x": int(pt[0]), "y": int(pt[1])}]
    if atype == "key":
        combo = str(act.get("combo") or "").lower()
        parts = [p for p in combo.split("+") if p]
        mods = [m for m in (_MOD_ALIASES.get(p) for p in parts[:-1]) if m]
        return [{"type": "key", "key_name": (parts[-1] if parts else combo) or "unknown",
                 "modifiers": mods}]
    if atype == "type":
        text = str(act.get("text") or "")
        if not text:
            return []
        inner = (exec_res.get("result") if isinstance(exec_res, dict)
                 and isinstance(exec_res.get("result"), dict) else exec_res)
        ax_set = isinstance(inner, dict) and inner.get("mode") == "ax_set_value"
        acts: list[dict[str, Any]] = []
        # resolvePoint priority is ref > cell > x/y; use the same order here
        # so the recorded focus click lands where the daemon actually clicked.
        pt = ref_center() or cell_point() or act_point()
        if ax_set:
            # The daemon replaced the field's whole value via AX — no
            # keystrokes were sent, so recording raw keys would teach an
            # insert where a replace happened. Emit the replayable
            # equivalent: click the field, select-all, then type.
            pt = pt or (bx + bw / 2, by + bh / 2)
            nx, ny = norm(*pt)
            acts = [{"type": "click", "norm_x": nx, "norm_y": ny,
                     "x": int(pt[0]), "y": int(pt[1])},
                    {"type": "key", "key_name": "a", "modifiers": ["cmd"]}]
        else:
            # CGEvent typing first clicks a targeted field and optionally
            # clears it; record that preparation or the keys land in an
            # unprepared/unfocused field in training.
            if pt is not None:
                nx, ny = norm(*pt)
                acts.append({"type": "click", "norm_x": nx, "norm_y": ny,
                             "x": int(pt[0]), "y": int(pt[1])})
            if act.get("clear"):
                acts += [{"type": "key", "key_name": "a", "modifiers": ["cmd"]},
                         {"type": "key", "key_name": "backspace"}]
        # ACTION_TYPES has no 'type' — emit one 'key' action per character,
        # exactly the keystrokes a CGEventTap recording produces (replayable).
        acts += [{"type": "key", "char": ch} for ch in text]
        if act.get("press_enter"):
            acts.append({"type": "key", "key_name": "return"})
        return acts
    if atype == "scroll":
        pt = _dataset_point(exec_res) or act_point() or ref_center() or (bx + bw / 2, by + bh / 2)
        nx, ny = norm(*pt)
        return [{"type": "scroll", "norm_x": nx, "norm_y": ny,
                 "scroll_dx": float(act.get("dx", 0) or 0),
                 "scroll_dy": float(act.get("dy", 0) or 0)}]
    if atype == "done":
        return [{"type": "done"}]
    return []


def run_agent_task(
    goal: str,
    *,
    provider: str = "auto",
    model: str | None = None,
    mode: str = "fast",
    max_steps: int = 50,
    vision: bool = False,
    base_url: str | None = None,
    api_key: str | None = None,
    status_file: Path | None = None,
    trace_file: Path | None = None,
    record_dir: Path | None = None,
    time_budget_s: float = 900.0,
    mock_plan: list[dict[str, Any]] | None = None,
    verify_done: bool = True,
    reflect: bool = True,
    checkpoint_file: Path | None = None,
    resume_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if provider == "auto" and not mock_plan:
        disc = discover_providers()
        provider = disc["recommended"]
    if not model:
        try:
            pinfo = next((p for p in discover_providers()["providers"] if p["id"] == provider), None)
            model = str(pinfo["default_model"]) if pinfo else "google/gemini-2.5-flash"
        except Exception:
            model = "google/gemini-2.5-flash"

    trace: list[dict[str, Any]] = []
    history_msgs: list[dict[str, str]] = []
    stop_reason = "max_steps"
    summary = ""
    plan: list[str] = []
    # Structured task state: durable facts the model chooses to remember,
    # surfaced in every prompt (survives the 8-message history window).
    notes: list[str] = []
    shot_path = Path("/tmp/mac-cua-agent-step.png")

    # Pilot state: stuck detection + recovery accounting
    act_sigs: list[str] = []  # recent action fingerprints (loop detection)
    prev_elems: set[str] | None = None
    prev_app: str | None = None
    prev_action_changed = False
    no_change_streak = 0
    error_streak = 0
    stuck_events = 0
    reflections = 0
    verify_rejections = 0
    verifier_errors = 0

    # Checkpoint/resume: a killed or timed-out run can continue from its last
    # step — plan, notes, trace, recent history and counters are enough since
    # every step re-observes the screen anyway.
    if resume_state:
        plan = [str(p)[:120] for p in (resume_state.get("plan") or [])][:12]
        notes = [str(n)[:200] for n in (resume_state.get("notes") or [])][-12:]
        trace = [t for t in (resume_state.get("trace") or []) if isinstance(t, dict)]
        history_msgs = [m for m in (resume_state.get("history_msgs") or [])
                        if isinstance(m, dict) and "role" in m and "content" in m][-24:]
        c = resume_state.get("counters") or {}
        act_sigs = [str(s) for s in (c.get("act_sigs") or [])][-6:]
        no_change_streak = int(c.get("no_change_streak", 0))
        error_streak = int(c.get("error_streak", 0))
        stuck_events = int(c.get("stuck_events", 0))
        reflections = int(c.get("reflections", 0))
        verify_rejections = int(c.get("verify_rejections", 0))

    def write_checkpoint() -> None:
        if checkpoint_file is None:
            return
        try:
            # Atomic temp+rename, same contract as the status file: a resume
            # must never load a torn checkpoint.
            checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=str(checkpoint_file.parent), prefix=checkpoint_file.name + ".", suffix=".tmp")
            try:
                with os.fdopen(tmp_fd, "w") as f:
                    f.write(json.dumps({
                        "version": 1,
                        "goal": goal,
                        "provider": provider,
                        "model": model,
                        "plan": plan,
                        "notes": notes,
                        "trace": trace,
                        "history_msgs": history_msgs[-24:],
                        # Preserve the run's recorded training steps so a
                        # resume+record exports the WHOLE episode, not just
                        # the post-resume tail.
                        "recorded_steps": recorded_steps if record else [],
                        "counters": {
                            "act_sigs": act_sigs[-6:],
                            "no_change_streak": no_change_streak,
                            "error_streak": error_streak,
                            "stuck_events": stuck_events,
                            "reflections": reflections,
                            "verify_rejections": verify_rejections,
                        },
                    }))
                os.replace(tmp_name, checkpoint_file)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        except Exception:
            pass  # checkpointing is best-effort; never kill a healthy task

    def write_status(running: bool, err: str = "") -> None:
        write_checkpoint()
        if status_file is None:
            return
        try:
            # Atomic temp+rename: a poller can never read a torn file, and a
            # status-write failure must not kill an otherwise healthy task.
            status_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=str(status_file.parent), prefix=status_file.name + ".", suffix=".tmp")
            try:
                with os.fdopen(tmp_fd, "w") as f:
                    f.write(json.dumps({
                        "running": running,
                        "goal": goal,
                        "provider": provider,
                        "model": model,
                        "steps_completed": len(trace),
                        "max_steps": max_steps,
                        "stop_reason": stop_reason if not running else "",
                        "summary": summary,
                        "error": err,
                        "plan": plan,
                        "trace": trace[-20:],
                    }))
                os.replace(tmp_name, status_file)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        except Exception:
            pass

    def llm(messages: list[dict[str, str]], system_prompt: str | None = None, image_b64: str | None = None) -> str:
        return call_llm(
            provider=provider, model=model, messages=messages, image_b64=image_b64,
            base_url=base_url, api_key=api_key, system_prompt=system_prompt,
        )

    write_status(True)
    pending_zoom: str | None = None

    # Pilot self-recording: the run's (observation -> action) pairs are written
    # as a Shadow Recorder episode, so successful runs become MLX training data.
    record = record_dir is not None
    recorded_steps: list[dict[str, Any]] = []
    if resume_state:
        recorded_steps.extend(
            s for s in (resume_state.get("recorded_steps") or []) if isinstance(s, dict)
        )
    run_error = ""

    def record_step(act: dict[str, Any], exec_res: Any, obs: dict[str, Any], atype: str) -> None:
        if not record:
            return
        for d_act in _to_dataset_actions(act, exec_res, obs, atype):
            gshape = obs.get("grid_tensor_shape") or []
            app = obs.get("app")
            recorded_steps.append({
                "step": len(recorded_steps),
                "app": app.get("name") if isinstance(app, dict) else str(app or ""),
                "bundle_id": str(obs.get("bundle_id") or (app.get("bundle_id") if isinstance(app, dict) else "") or ""),
                "bounds": obs.get("bounds") or {},
                "grid": {"cols": int(gshape[1]) if len(gshape) > 1 else 24,
                         "rows": int(gshape[0]) if gshape else 14,
                         "micro_sub": 5},
                "element_count": len(obs.get("elements") or []),
                "action": d_act,
                "state_embedding": obs.get("state_embedding") or [],
                "grid_tensor_shape": gshape,
                "grid_tensor": obs.get("grid_tensor") or [],
            })

    t_start = time.time()
    deadline = t_start + time_budget_s if time_budget_s and time_budget_s > 0 else None

    # A Stop request (Studio /api/agent/stop, launchd) arrives as SIGTERM, and
    # Ctrl+C as SIGINT — route both through a flag checked at the loop top so
    # teardown still writes the recorded episode, status file, and trace
    # instead of dying mid-loop with everything only in memory.
    stop_req = {"requested": False}

    def _stop_requested(*_a: Any) -> None:
        stop_req["requested"] = True

    # signal.signal only works on the main thread — cua_task runs this on a
    # worker thread, where graceful stop is the kill-switch check instead.
    prev_sigterm = prev_sigint = None
    if threading.current_thread() is threading.main_thread():
        try:
            prev_sigterm = signal.signal(signal.SIGTERM, _stop_requested)
            prev_sigint = signal.signal(signal.SIGINT, _stop_requested)
        except ValueError:
            prev_sigterm = prev_sigint = None

    def rpc_retry(fn: Any, *a: Any, **kw: Any) -> Any:
        # A transient socket blip shouldn't kill a 20-minute run: retry the
        # call once after a beat before treating it as a daemon failure.
        try:
            return fn(*a, **kw)
        except Exception:
            time.sleep(1.0)
            return fn(*a, **kw)

    with MacCUA(auto_start=True) as mac:
        for step in range(max_steps):
            if stop_req["requested"]:
                stop_reason = "interrupted"
                break
            # A wall-clock cap alongside max_steps: a flaky provider can spend
            # minutes inside LLM retries on a single step.
            if deadline is not None and time.time() > deadline:
                stop_reason = "timeout"
                break
            try:
                ks = rpc_retry(mac.status).get("kill_switch") or {}
            except Exception as exc:
                stop_reason = f"daemon_error: {exc}"
                run_error = str(exc)
                break
            if ks.get("tripped"):
                stop_reason = f"kill_switch: {ks.get('reason', '')}"
                break

            t_obs0 = time.perf_counter()
            try:
                obs = rpc_retry(
                    mac.observe,
                    mode="fast" if pending_zoom else mode,
                    cell=pending_zoom,
                    save_screenshot=str(shot_path) if vision else None,
                    include_embeddings=record,
                    include_grid_tensor=record,
                )
            except Exception as exc:
                stop_reason = f"daemon_error: {exc}"
                run_error = str(exc)
                break
            obs_ms = round((time.perf_counter() - t_obs0) * 1000, 1)
            used_zoom = pending_zoom
            pending_zoom = None

            # Stuck detection: screen effectively unchanged since the previous
            # observation means the last action did nothing visible. Skip the
            # check entirely when the action already reported a change — the
            # daemon re-baselines state_delta after a verified click, so a 0
            # delta there is expected, not a failure.
            if prev_action_changed:
                no_change_streak = 0
            elif screen_unchanged(obs, prev_elems, prev_app):
                no_change_streak += 1
            else:
                no_change_streak = 0
            prev_action_changed = False
            prev_elems = signature_set(obs)
            prev_app = obs.get("app")

            img_b64: str | None = None
            if vision and shot_path.is_file():
                img_b64 = base64.b64encode(shot_path.read_bytes()).decode("ascii")

            scene_txt = format_scene_graph(obs)
            budget_txt = (f", {max(0, int(deadline - time.time()))}s left"
                          if deadline is not None else "")
            user_msg = f"Goal: {goal}\nStep {step + 1}/{max_steps}{budget_txt}"
            if plan:
                user_msg += f"\nCurrent plan: {json.dumps(plan)}"
            if notes:
                user_msg += f"\nYour notes (durable memory): {json.dumps(notes[-12:])}"

            # STUCK injection: repeated no-change, repeated errors, or a
            # mechanically looping action choice gets a hard warning + compact
            # trace, plus (bounded) an LLM coach strategy.
            looping = action_looping(act_sigs)
            if no_change_streak >= 2 or error_streak >= 2 or looping:
                stuck_events += 1
                if stuck_events > 3:
                    stop_reason = "stuck_no_progress"
                    break
                # Recovery ladder: first stuck = warning+coach; second = force
                # a replan (clear the plan so the model rebuilds strategy
                # instead of grinding the same sub-goal).
                if stuck_events >= 2:
                    plan = []
                hint: str | None = None
                if reflect and mock_plan is None and reflections < 3:
                    try:
                        raw = llm(
                            [{"role": "user", "content":
                                f"Goal: {goal}\nRecent trace:\n{compact_trace(trace)}\n\nCurrent screen:\n{scene_txt}"}],
                            system_prompt=REFLECT_PROMPT)
                        hint = str(extract_json_action(raw).get("strategy") or "") or None
                    except Exception:
                        hint = None
                    reflections += 1
                why = ("screen unchanged" if no_change_streak >= 2 else
                       "repeated action errors" if error_streak >= 2 else
                       "repeating the same action")
                user_msg += (
                    f"\n\nSTUCK WARNING ({why}, event {stuck_events}/3): your recent actions are not working."
                    f"\nRecent trace:\n{compact_trace(trace)}"
                )
                if hint:
                    user_msg += f"\nCoach strategy: {hint}"
                user_msg += "\nAbandon the failed tactic NOW and try a fundamentally different approach."
                no_change_streak = 0
                error_streak = 0
                act_sigs.clear()  # the loop was named — a repeat now is a NEW loop
                prev_elems = None  # next observation is a fresh comparison point
                prev_app = None

            user_msg += f"\n\n{scene_txt}"
            turn_msgs = history_msgs[-8:] + [{"role": "user", "content": user_msg}]

            t_llm0 = time.perf_counter()
            if mock_plan is not None:
                act = mock_plan[min(step, len(mock_plan) - 1)]
                raw_reply = json.dumps(act)
            else:
                # A real pilot survives flaky LLM calls: up to 3 attempts,
                # feeding parse failures back so the model can self-correct.
                act = None
                last_exc: Exception | None = None
                retry_msgs = list(turn_msgs)
                for attempt in range(3):
                    if deadline is not None and time.time() > deadline:
                        break  # no more provider calls once the budget is gone
                    try:
                        raw_reply = llm(retry_msgs, image_b64=img_b64 if attempt == 0 else None)
                        act = extract_json_action(raw_reply)
                        break
                    except Exception as exc:
                        last_exc = exc
                        retry_msgs = list(turn_msgs) + [
                            {"role": "assistant", "content": locals().get("raw_reply", "")[:400]},
                            {"role": "user", "content": f"That reply failed ({str(exc)[:120]}). Respond with STRICTLY ONE valid JSON action object, nothing else."},
                        ]
                        time.sleep(0.6 * (attempt + 1))
                if act is None:
                    exc = last_exc or RuntimeError("llm failed")
                    if deadline is not None and time.time() > deadline:
                        stop_reason = "timeout"
                    else:
                        stop_reason = f"llm_error: {exc}"
                        run_error = str(exc)
                    write_status(False, str(exc))
                    break
            llm_ms = round((time.perf_counter() - t_llm0) * 1000, 1)

            # The budget may have been consumed inside the LLM call — never
            # execute a desktop action after the deadline.
            if deadline is not None and time.time() > deadline:
                stop_reason = "timeout"
                break

            if isinstance(act.get("plan"), list):
                # Plan items may be strings or {step, status}; render statuses
                # so the model tracks which sub-goals are actually done.
                plan = []
                for p in act["plan"][:12]:
                    if isinstance(p, dict):
                        st = "done" if str(p.get("status", "")).lower() in ("done", "complete", "completed") else "todo"
                        plan.append(f"[{'x' if st == 'done' else ' '}] {str(p.get('step', p))[:118]}")
                    else:
                        plan.append(str(p)[:120])

            # Re-check kill switch + stop signal right after the LLM wait,
            # before touching mouse/keyboard. The stop flag is checked first
            # (a pending Stop shouldn't need a daemon query at all) and again
            # last, so a Stop landing during the status RPC can't dispatch.
            if stop_req["requested"]:
                stop_reason = "interrupted"
                break
            try:
                ks = rpc_retry(mac.status).get("kill_switch") or {}
            except Exception as exc:
                # Daemon gone mid-run — never dispatch blindly, and fall
                # through to teardown so the episode/trace are still saved.
                stop_reason = f"daemon_error: {exc}"
                run_error = str(exc)
                break
            if ks.get("tripped"):
                stop_reason = f"kill_switch: {ks.get('reason', '')}"
                break
            if stop_req["requested"]:
                stop_reason = "interrupted"
                break
            # rpc_retry's backoff may have consumed the last of the budget —
            # never dispatch a desktop action past the deadline.
            if deadline is not None and time.time() > deadline:
                stop_reason = "timeout"
                break

            atype = str(act.get("action") or "").lower()
            thought = str(act.get("thought") or "")
            exec_res: Any = {}
            recorded_inline = False
            try:
                if atype == "done":
                    # Independent verification before accepting completion —
                    # EVERY done is checked; the agent cannot exhaust the
                    # verifier into accepting a false completion.
                    if verify_done and mock_plan is None:
                        try:
                            obs2 = mac.observe(mode="fast", save_screenshot=str(shot_path) if vision else None)
                            clip = ""
                            try:
                                if task_touched_clipboard(trace, goal):
                                    clip = mac.clipboard_get()
                            except Exception:
                                clip = ""
                            v_img: str | None = None
                            if vision and shot_path.is_file():
                                v_img = base64.b64encode(shot_path.read_bytes()).decode("ascii")
                            v_msg = [{"role": "user", "content":
                                      f"Goal: {goal}\n\nAgent's recent actions:\n{compact_trace(trace, 8)}\n\nClipboard contents: {clip[:200]!r}\n\nCurrent desktop observation:\n{format_scene_graph(obs2)}"}]
                            try:
                                raw_v = llm(v_msg, system_prompt=VERIFIER_PROMPT, image_b64=v_img)
                            except Exception:
                                if not v_img:
                                    raise
                                raw_v = llm(v_msg, system_prompt=VERIFIER_PROMPT)  # text-only models: retry without screenshot
                            verdict = extract_json_action(raw_v)
                            if not isinstance(verdict, dict):
                                raise ValueError(f"Verifier verdict is not an object: {str(verdict)[:200]}")
                            verifier_errors = 0  # a returned verdict clears the infra-error streak
                            if verdict.get("complete") is True:
                                summary = str(act.get("summary") or thought or "Task complete.")
                                stop_reason = "done_verified"
                                record_step(act, {"done": True}, obs, atype)
                                trace.append({"step": step + 1, "zoom": used_zoom, "obs_ms": obs_ms, "llm_ms": llm_ms, "thought": thought, "action": act, "result": {"done": True, "verified": True}})
                                write_status(True)
                                break
                            reason = str(verdict.get("reason") or "goal not yet satisfied")
                            verify_rejections += 1
                            trace.append({"step": step + 1, "zoom": used_zoom, "obs_ms": obs_ms, "llm_ms": llm_ms, "thought": thought, "action": act, "result": {"done_rejected": True, "reason": reason}})
                            if verify_rejections >= 3:
                                stop_reason = "verifier_rejected"
                                write_status(True)
                                break
                            history_msgs.append({"role": "user", "content": f"Step {step + 1} App={obs.get('app')} Zoom={used_zoom} Count={obs.get('count')}"})
                            history_msgs.append({"role": "assistant", "content": raw_reply})
                            history_msgs.append({"role": "user", "content":
                                f"VERIFIER REJECTED your done: {reason}. Continue working — do not claim done again until this is actually fixed."})
                            write_status(True)
                            continue
                        except Exception:
                            # Verifier itself failed — do NOT silently accept
                            # the done. Tell the model to keep working; a few
                            # consecutive verifier failures end the run as an
                            # honest infrastructure error, not a false success.
                            verifier_errors += 1
                            trace.append({"step": step + 1, "action": act, "result": {"verifier_error": True}})
                            if verifier_errors >= 3:
                                stop_reason = "verifier_unavailable"
                                write_status(True)
                                break
                            history_msgs.append({"role": "user", "content":
                                "Done could not be verified (verifier error). Keep working and re-emit done when finished."})
                            write_status(True)
                            continue
                    summary = str(act.get("summary") or thought or "Task complete.")
                    stop_reason = "done"
                    record_step(act, {"done": True}, obs, atype)
                    trace.append({"step": step + 1, "zoom": used_zoom, "obs_ms": obs_ms, "llm_ms": llm_ms, "thought": thought, "action": act, "result": {"done": True, "verified": False}})
                    write_status(True)
                    break
                elif atype == "zoom_cell":
                    pending_zoom = str(act.get("cell") or "").strip().upper()
                    exec_res = {"zoom_scheduled": pending_zoom}
                elif atype == "focus":
                    exec_res = mac.focus(str(act.get("app") or ""), launch=bool(act.get("launch", True)))
                elif atype in ("click", "click_cell"):
                    ck: dict[str, Any] = {}
                    for k in ("ref", "cell", "cell_dx", "cell_dy", "x", "y", "button", "clicks", "modifiers", "use_ax", "smooth"):
                        if k in act and act[k] is not None:
                            ck[k] = act[k]
                    if bool(act.get("verify", True)):
                        exec_res = mac.click_and_verify(**ck)
                    else:
                        exec_res = mac.click(**ck)
                elif atype == "type":
                    tk: dict[str, Any] = {"text": str(act.get("text") or ""), "verify": True}
                    for k in ("ref", "cell", "cell_dx", "cell_dy", "x", "y", "clear", "press_enter"):
                        if k in act and act[k] is not None:
                            tk[k] = act[k]
                    exec_res = mac.rpc("type", tk)
                elif atype == "key":
                    # No verify here: invisible-but-successful combos (cmd+c)
                    # would false-alarm. The daemon still supports verify=true
                    # for callers that need it.
                    exec_res = mac.key(str(act.get("combo") or ""))
                elif atype == "scroll":
                    exec_res = mac.scroll(dx=int(act.get("dx", 0)), dy=int(act.get("dy", -5)), ref=act.get("ref"), verify=True)
                elif atype == "drag":
                    dk = {k: act[k] for k in ("from_ref", "to_ref", "from_cell", "to_cell", "x1", "y1", "x2", "y2") if k in act}
                    exec_res = mac.drag(verify=True, **dk)
                elif atype == "batch":
                    subs = act.get("actions") or []
                    # Mirror daemon validation exactly: one malformed op
                    # aborts the whole batch before anything runs — the
                    # recorded path must not partially execute what the
                    # atomic path would reject.
                    if record and all(isinstance(s, dict) for s in subs):
                        # Recording needs a true (screen, action) pair per
                        # sub-op: executing the batch atomically would pair
                        # every sub-op with the pre-batch observation, even
                        # ones that ran against a screen the batch itself
                        # changed. Run each op as a batch-of-one with a fresh
                        # observation so the recorded state matches reality.
                        recorded_inline = True
                        results: list[Any] = []
                        for sub in subs:
                            # A recorded batch is not atomic — re-check the
                            # exit conditions between ops so Stop, the
                            # deadline, and the kill switch still bite.
                            if stop_req["requested"] or (
                                    deadline is not None and time.time() > deadline):
                                break
                            try:
                                if (rpc_retry(mac.status).get("kill_switch") or {}).get("tripped"):
                                    break
                            except Exception:
                                break  # daemon gone — surface via the trace
                            sub_t = str(sub.get("op") or sub.get("action") or "").lower()
                            sub_dispatch: dict[str, Any] = sub
                            if sub_t in _RECORDABLE_OPS:
                                # Settle briefly so the stream delivers the
                                # frame showing the previous op's effect —
                                # SCStream repaint can lag ~1-2 frames.
                                time.sleep(0.09)
                                sub_obs = rpc_retry(
                                    mac.observe,
                                    mode="fast", cell=None,
                                    include_embeddings=True,
                                    include_grid_tensor=True,
                                )
                                # That observe rebuilds refCache, so a ref
                                # the model picked from the step observation
                                # now resolves to a DIFFERENT element. Pin it
                                # to the coordinates of the element the model
                                # actually meant before dispatching — except
                                # for "type", where the ref must reach the
                                # daemon so it can AX-set the value (replace);
                                # a coordinate pin would fall back to
                                # click-and-type and insert into the existing
                                # text. Stable refs cannot remap to a
                                # different element, only go stale (410).
                                if sub.get("ref"):
                                    want = str(sub["ref"]).lstrip("@")
                                    box = next(
                                        (e.get("box") for e in (obs.get("elements") or [])
                                         if str(e.get("ref") or "").lstrip("@") == want),
                                        None)
                                    if sub_t == "type":
                                        # Keep the ref so the daemon can
                                        # AX-set (replace) — but a ref keys
                                        # on axPath, and a layout change can
                                        # rebind it to a DIFFERENT control.
                                        # expect_box lets the daemon detect
                                        # that drift and refuse instead of
                                        # overwriting the wrong field.
                                        if isinstance(box, dict):
                                            sub_dispatch["expect_box"] = box
                                    elif isinstance(box, dict):
                                        sub_dispatch = {k: v for k, v in sub.items() if k != "ref"}
                                        sub_dispatch["x"] = float(box.get("cx", float(box.get("x", 0)) + float(box.get("w", 0)) / 2))
                                        sub_dispatch["y"] = float(box.get("cy", float(box.get("y", 0)) + float(box.get("h", 0)) / 2))
                                    else:
                                        res_i = {"error": f"ref @{want} not found in the step observation"}
                                        results.append(res_i)
                                        record_step({**sub, "action": sub_t}, res_i, sub_obs, sub_t)
                                        break
                            else:
                                # Non-recordable ops (wait_for_change, focus,
                                # waits) get no label — and a fresh observe
                                # would re-baseline wait_for_change onto the
                                # already-updated screen, making it wait for
                                # a change that already happened.
                                sub_obs = obs
                            r = mac.batch([sub_dispatch], stop_on_error=True)
                            res_i = (r.get("results") or [r])[0] if isinstance(r, dict) else r
                            results.append(res_i)
                            record_step({**sub, "action": sub_t}, res_i, sub_obs, sub_t)
                            if isinstance(res_i, dict) and (res_i.get("error") or res_i.get("ok") is False):
                                break  # stop_on_error semantics
                        exec_res = {
                            "ok": all(not (isinstance(r, dict) and (r.get("error") or r.get("ok") is False))
                                      for r in results),
                            "results": results,
                        }
                    else:
                        exec_res = mac.batch(act.get("actions") or [])
                elif atype == "apps":
                    exec_res = mac.apps(filter_text=act.get("filter"))
                elif atype == "clipboard_get":
                    exec_res = {"text": mac.clipboard_get()}
                elif atype == "clipboard_set":
                    exec_res = mac.clipboard_set(str(act.get("text") or ""))
                elif atype == "note":
                    # Durable pilot memory: facts the model chooses to keep are
                    # replayed in every prompt (unlike the 8-message window).
                    text = str(act.get("text") or "").strip()[:200]
                    if text:
                        notes.append(text)
                        del notes[:-12]
                    exec_res = {"ok": True, "notes": len(notes)}
                elif atype == "wait":
                    ms = max(50, min(5000, int(act.get("ms", 400))))
                    time.sleep(ms / 1000.0)
                    exec_res = {"slept_ms": ms}
                elif atype == "teach_icon":
                    if not act.get("label"):
                        exec_res = {"error": "teach_icon requires 'label'"}
                    else:
                        tk2: dict[str, Any] = {"label": str(act["label"])}
                        # Resolve refs against the observation the model just
                        # saw — the daemon's refCache can be rebuilt by a
                        # Studio/remote refresh in between, remapping @uN to a
                        # different element. A concrete box is stable.
                        if act.get("ref"):
                            want = str(act["ref"]).lstrip("@")
                            box = next(
                                (e.get("box") for e in (obs.get("elements") or [])
                                 if str(e.get("ref") or "").lstrip("@") == want),
                                None)
                            if isinstance(box, dict):
                                tk2["box"] = {k: box[k] for k in ("x", "y", "w", "h") if k in box}
                                exec_res = mac.rpc("teach_icon", tk2)
                            else:
                                exec_res = {"error": f"ref @{want} not found in the current observation"}
                        else:
                            for k in ("id", "cell", "x", "y", "size"):
                                if k in act and act[k] is not None:
                                    tk2[k] = act[k]
                            exec_res = mac.rpc("teach_icon", tk2)
                elif atype == "wait_for":
                    wk2: dict[str, Any] = {"timeout_ms": max(200, min(30000, int(act.get("timeout_ms", 8000))))}
                    for k in ("poll_ms", "ref_gone", "ref_present", "text", "text_gone", "app"):
                        if act.get(k) is not None:
                            wk2[k] = act[k]
                    exec_res = mac.rpc("wait_for", wk2)
                elif atype == "wait_for_change":
                    wk: dict[str, Any] = {"timeout_ms": max(200, min(15000, int(act.get("timeout_ms", 4000))))}
                    if act.get("min_delta") is not None:
                        wk["min_delta"] = float(act["min_delta"])
                    if act.get("app"):
                        wk["app"] = str(act["app"])
                    exec_res = mac.wait_for_change(**wk)
                else:
                    exec_res = {"error": f"Unknown action '{atype}'"}
            except MacCUAError as exc:
                exec_res = {"error": str(exc)}
                if "kill switch" in str(exc).lower():
                    stop_reason = str(exc)
                    trace.append({"step": step + 1, "zoom": used_zoom, "obs_ms": obs_ms, "llm_ms": llm_ms, "thought": thought, "action": act, "result": exec_res})
                    break

            if isinstance(exec_res, dict) and (exec_res.get("error") or exec_res.get("ok") is False):
                error_streak += 1
            else:
                error_streak = 0
            prev_action_changed = result_indicates_change(exec_res) or (
                # A successful teach_icon persists state without a visible
                # screen change — it IS progress, so it must reset the streak.
                atype == "teach_icon" and isinstance(exec_res, dict)
                and exec_res.get("ok") is True and not exec_res.get("error")
            )
            act_sigs.append(action_sig(act))

            if not recorded_inline:
                record_step(act, exec_res, obs, atype)
            trace.append({"step": step + 1, "zoom": used_zoom, "obs_ms": obs_ms, "llm_ms": llm_ms, "thought": thought, "action": act, "result": exec_res})
            history_msgs.append({"role": "user", "content": f"Step {step + 1} App={obs.get('app')} Zoom={used_zoom} Count={obs.get('count')}"})
            history_msgs.append({"role": "assistant", "content": f"{raw_reply}\nResult: {json.dumps(exec_res)[:240]}"})
            write_status(True)
            if not pending_zoom:
                time.sleep(0.18)

    if prev_sigterm is not None:
        signal.signal(signal.SIGTERM, prev_sigterm)
    if prev_sigint is not None:
        signal.signal(signal.SIGINT, prev_sigint)
    write_status(False)
    result = {
        "ok": stop_reason in ("done", "done_verified"),
        "goal": goal,
        "provider": provider,
        "model": model,
        "stop_reason": stop_reason,
        "summary": summary,
        "plan": plan,
        "steps": len(trace),
        "error": run_error,
        "elapsed_s": round(time.time() - t_start, 2),
        "diagnostics": {
            "stuck_events": stuck_events,
            "verify_rejections": verify_rejections,
            "reflections": reflections,
        },
        "trace": trace,
    }
    if record_dir is not None and recorded_steps:
        try:
            record_dir.mkdir(parents=True, exist_ok=True)
            meta = {"task": goal, "source": "pilot", "provider": provider,
                    "model": model, "ok": result["ok"],
                    "stop_reason": stop_reason, "steps": len(recorded_steps)}
            # Atomic temp+rename at mode 0600: a planted steps.jsonl symlink
            # can't redirect the write outside record_dir, and typed text in
            # the episode stays readable by the owner only.
            def _write_episode_file(name: str, text: str) -> None:
                tmp_fd, tmp_name = tempfile.mkstemp(
                    dir=str(record_dir), prefix=name + ".", suffix=".tmp")
                try:
                    os.fchmod(tmp_fd, 0o600)
                    with os.fdopen(tmp_fd, "w") as f:
                        f.write(text)
                    os.replace(tmp_name, str(record_dir / name))
                except Exception:
                    Path(tmp_name).unlink(missing_ok=True)
                    raise

            _write_episode_file(
                "steps.jsonl", "".join(json.dumps(s) + "\n" for s in recorded_steps))
            _write_episode_file("meta.json", json.dumps(meta, indent=2))
        except Exception:
            pass  # recording is best-effort; never fail a completed task
        result["recorded_episode"] = str(record_dir)
    if trace_file is not None:
        try:
            # Full trace persisted for post-mortem debugging and for replaying
            # successful runs into the MLX trainer. Atomic, never fatal.
            trace_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_fd, tmp_name = tempfile.mkstemp(
                dir=str(trace_file.parent), prefix=trace_file.name + ".", suffix=".tmp")
            try:
                with os.fdopen(tmp_fd, "w") as f:
                    f.write(json.dumps(result, indent=2))
                os.replace(tmp_name, trace_file)
            except Exception:
                Path(tmp_name).unlink(missing_ok=True)
                raise
        except Exception:
            pass
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Run natural-language mac-cua Agent Loop")
    ap.add_argument("goal", nargs="?", help="Natural language task goal")
    ap.add_argument("--providers", action="store_true", help="List detected providers and exit")
    ap.add_argument("--provider", default="auto", choices=["auto", "deepseek", "gemini", "anthropic", "openrouter", "openai", "ollama"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--mode", default="fast", choices=["fast", "tiled", "accurate"])
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--vision", action="store_true", help="Attach live PNG screenshot to LLM requests")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--status-file", default=None)
    ap.add_argument("--trace-file", default=None, help="Persist the full result incl. every step's trace to this JSON path")
    ap.add_argument("--record-dir", default=None, help="Record the run as a Shadow Recorder episode (steps.jsonl + meta.json) for MLX training")
    ap.add_argument("--record", action="store_true", help="Auto-record into ~/.mac-cua/datasets/<ts>-<slug> so every pilot run feeds the default training corpus")
    ap.add_argument("--timeout", type=float, default=900.0, help="Wall-clock budget in seconds (0 = unlimited)")
    ap.add_argument("--checkpoint", default=None, help="Write resumable task state to this JSON path after every step")
    ap.add_argument("--resume", default=None, help="Resume a task from a --checkpoint file (goal optional; budget counts fresh)")
    ap.add_argument("--no-verify", action="store_true", help="Accept 'done' without independent completion verification")
    ap.add_argument("--no-reflect", action="store_true", help="Disable LLM coach calls when the loop gets stuck")
    args = ap.parse_args()

    if args.providers:
        print(json.dumps(discover_providers(), indent=2))
        return 0

    resume_state = None
    if args.resume:
        try:
            resume_state = json.loads(Path(args.resume).read_text())
        except Exception as e:
            print(json.dumps({"ok": False, "error": f"cannot load checkpoint {args.resume}: {e}"}))
            return 2
        if not args.goal:
            args.goal = str(resume_state.get("goal") or "")
        # A checkpoint knows which provider/model produced it — a bare
        # --resume must reuse them instead of silently defaulting back to
        # the first discovered provider (e.g. an Ollama-only user resuming
        # would otherwise fail demanding a DeepSeek key).
        if args.provider == "auto":
            args.provider = str(resume_state.get("provider") or "auto")
        if args.model is None:
            args.model = resume_state.get("model")
    if not args.goal:
        ap.error("Provide a goal string (or --providers/--resume)")

    record_dir = Path(args.record_dir) if args.record_dir else None
    if args.record and record_dir is None:
        slug = re.sub(r"[^a-z0-9]+", "-", args.goal.lower())[:40].strip("-") or "task"
        record_dir = Path.home() / ".mac-cua" / "datasets" / f"{int(time.time())}-{slug}-{os.getpid()}"

    res = run_agent_task(
        args.goal,
        provider=args.provider,
        model=args.model,
        mode=args.mode,
        max_steps=args.max_steps,
        vision=args.vision,
        base_url=args.base_url,
        status_file=Path(args.status_file) if args.status_file else None,
        trace_file=Path(args.trace_file) if args.trace_file else None,
        record_dir=record_dir,
        time_budget_s=args.timeout,
        verify_done=not args.no_verify,
        reflect=not args.no_reflect,
        # --checkpoint is the WRITE target; --resume only seeds the start
        # state, so `agent --resume a.json --checkpoint b.json` continues a
        # run without destroying the original save point. A bare --resume
        # advances its own file in place.
        checkpoint_file=Path(args.checkpoint or args.resume) if (args.resume or args.checkpoint) else None,
        resume_state=resume_state,
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
