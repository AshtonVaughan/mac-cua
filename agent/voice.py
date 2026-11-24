#!/usr/bin/env python3
"""Voice assistant for mac-cua: mic -> Whisper STT -> LLM router -> agent pilot / chat -> TTS.

Talk to the assistant; it either answers conversationally or hands the request
to the computer-use pilot (agent/loop.py) to operate the Mac. Speech-to-text
runs on-device via mlx-whisper; replies use the native `say` synthesizer.

Modes:
  default  hands-free: records when it hears speech, stops on silence
  --ptt    push-to-talk: Enter starts/stops each utterance
  --text   pipe one utterance through the pipeline without a mic (testing)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(PROJ / "sdk" / "python"))

import numpy as np  # noqa: E402

from loop import call_llm, discover_providers, run_agent_task  # noqa: E402

SAMPLE_RATE = 16000
DEFAULT_WHISPER = "mlx-community/whisper-large-v3-turbo"


class MicUnavailable(Exception):
    """The microphone could not be opened — a fatal condition, not silence."""


# Affirmative cues for the dual-gate: kept to words that can't plausibly
# appear in a refusal or in injected prose (no "approve"/"proceed"/"right").
_YES_WORDS = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "affirmative",
              "absolutely", "certainly", "definitely", "alright"}
_YES_PHRASES = ("go ahead", "do it", "run it", "go for it", "sounds good", "looks good",
                "please proceed", "why not", "of course", "be my guest", "let's do", "lets do")
# Strong refusals for the offline fallback.
_NO_STRONG = {"no", "nope", "nah", "cancel", "never", "negative", "don't", "dont", "not"}
# Offline-only veto adds "stop": with no model available we can't tell
# "yes, stop the music" from "okay, please stop", so we decline either way.
_NO_WORDS = _NO_STRONG | {"stop"}
# Deferrals are not approvals: "let's do that later" must not run the task.
_DEFER_WORDS = {"later", "afterwards", "maybe", "wait"}
_DEFER_PHRASES = ("not now", "in a bit", "hold on", "some other time", "another time")


ROUTER_PROMPT = """You are the front-door router for a voice assistant that can both chat and operate this Mac.
Given the user's spoken utterance and the recent conversation, reply with STRICTLY ONE valid JSON object:

- The user wants something DONE on the computer (open/focus an app, click, type, browse, search, change a setting, a multi-step workflow):
  {"mode":"task","goal":"<self-contained instruction for the computer-use pilot>"}
- Anything else (a question, conversation, "what can you do", math you can answer):
  {"mode":"chat","answer":"<short spoken reply, 1-3 sentences, no markdown, no lists>"}
- The user wants the assistant to stop listening/quit:
  {"mode":"exit"}

Rules:
- Task goals must be self-contained: resolve "it"/"that app"/"the window" using conversation history and the assistant's own past actions.
- Never wrap the JSON in markdown fences or prose.
"""


class VoiceAssistant:
    def __init__(
        self,
        *,
        whisper_repo: str = DEFAULT_WHISPER,
        voice: str = "Samantha",
        provider: str = "auto",
        model: str | None = None,
        vision: bool = False,
        max_steps: int = 50,
        record: bool = False,
        speak: bool = True,
        confirm_tasks: bool = True,
    ) -> None:
        self.whisper_repo = whisper_repo
        self.voice = voice
        self.vision = vision
        self.max_steps = max_steps
        self.record = record
        self.speak_enabled = speak
        # Hands-free mode cannot tell the operator from ambient speech, so a
        # task never runs on a bare utterance — it asks for a spoken "yes".
        self.confirm_tasks = confirm_tasks
        self.history: list[dict[str, str]] = []

        disc = discover_providers()
        self.provider = disc["recommended"] if provider == "auto" else provider
        if model:
            self.model = model
        else:
            pinfo = next((p for p in disc["providers"] if p["id"] == self.provider), None)
            self.model = str(pinfo["default_model"]) if pinfo else "google/gemini-2.5-flash"

        self._whisper_warned = False
        try:
            import mlx_whisper  # noqa: F401
            self._mlx_whisper = mlx_whisper
        except ImportError:
            self._mlx_whisper = None

    # ---------- output ----------

    def say(self, text: str) -> None:
        print(f"\033[96m[assistant]\033[0m {text}", flush=True)
        if not self.speak_enabled or not text.strip():
            return
        try:
            # Blocking on purpose: the mic must not hear our own reply.
            subprocess.run(["say", "-v", self.voice, "-r", "210", text], check=False)
        except Exception as e:
            print(f"[voice] say failed: {e}", file=sys.stderr)

    # ---------- mic capture ----------

    def _record_push_to_talk(self) -> np.ndarray | None:
        import sounddevice as sd

        frames: list[np.ndarray] = []
        stop = threading.Event()

        def wait_enter() -> None:
            sys.stdin.readline()
            stop.set()

        input("press Enter to start talking... ")
        t = threading.Thread(target=wait_enter, daemon=True)
        t.start()
        print("\033[92m[listening — Enter to stop]\033[0m", flush=True)
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
                while not stop.is_set():
                    block, _ = stream.read(960)
                    frames.append(block.copy())
        except Exception as e:
            raise MicUnavailable(
                f"mic error: {e} — grant Microphone permission to this terminal") from e
        if not frames:
            return None
        return np.concatenate(frames).reshape(-1)

    def _record_auto(self, *, quick: bool = False) -> np.ndarray | None:
        """Energy-VAD: arm on speech, stop on ~0.9s of silence.

        quick=True skips the ~0.5s noise-floor calibration and reuses the
        threshold from the previous capture — needed when the reply can start
        immediately (a confirmation "yes" would otherwise be eaten by the
        calibration window).
        """
        import sounddevice as sd

        block_n = 480  # 30 ms
        try:
            with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32") as stream:
                thresh = getattr(self, "_vad_thresh", None)
                if not quick or thresh is None:
                    # Measure ambient noise (~0.5s) to set the speech threshold.
                    floor_samples: list[float] = []
                    for _ in range(16):
                        block, _ = stream.read(block_n)
                        floor_samples.append(float(np.sqrt(np.mean(block * block))))
                    floor = float(np.mean(floor_samples)) if floor_samples else 0.0
                    thresh = max(floor * 3.5, 0.006)
                self._vad_thresh = thresh

                frames: list[np.ndarray] = []
                # Pre-roll: the blocks examined while arming are already speech
                # — keep them so Whisper hears the start of the utterance.
                preroll: deque[np.ndarray] = deque(maxlen=4)
                armed_streak = 0
                silent_streak = 0
                speech = False
                deadline = time.time() + 15.0  # give up if nobody talks
                max_deadline = deadline + 45.0
                print("\033[92m[listening]\033[0m", flush=True)
                while time.time() < max_deadline:
                    block, _ = stream.read(block_n)
                    rms = float(np.sqrt(np.mean(block * block)))
                    if not speech:
                        if rms <= thresh:
                            armed_streak = 0
                            preroll.append(block.copy())
                            if time.time() > deadline:
                                return None
                            continue
                        armed_streak += 1
                        if armed_streak < 3:
                            preroll.append(block.copy())
                            continue
                        speech = True
                        frames.extend(preroll)
                    frames.append(block.copy())
                    if rms < thresh * 0.8:
                        silent_streak += 1
                        if silent_streak >= 30:  # ~0.9s of silence ends the utterance
                            break
                    else:
                        silent_streak = 0
        except Exception as e:
            raise MicUnavailable(
                f"mic error: {e} — grant Microphone permission to this terminal") from e
        if not speech or not frames:
            return None
        return np.concatenate(frames).reshape(-1)

    # ---------- STT / router / pilot ----------

    def transcribe(self, audio: np.ndarray) -> str:
        if self._mlx_whisper is None:
            if not self._whisper_warned:
                print("[voice] mlx-whisper not installed: .venv/bin/pip install mlx-whisper", file=sys.stderr)
                self._whisper_warned = True
            return ""
        try:
            res = self._mlx_whisper.transcribe(
                audio,
                path_or_hf_repo=self.whisper_repo,
                condition_on_previous_text=False,
                verbose=False,
            )
            return str(res.get("text") or "").strip()
        except Exception as e:
            print(f"[voice] transcription failed: {e}", file=sys.stderr)
            return ""

    def route(self, text: str) -> dict[str, Any]:
        msgs = self.history[-6:] + [{"role": "user", "content": text}]
        try:
            raw = call_llm(provider=self.provider, model=self.model, messages=msgs,
                           system_prompt=ROUTER_PROMPT)
        except Exception as e:
            return {"mode": "chat", "answer": f"I couldn't reach the language model: {e}"}
        try:
            # raw_decode stops at the first complete object: trailing prose,
            # markdown fences, or a second object can't poison the parse.
            start = raw.find("{")
            obj, _ = json.JSONDecoder().raw_decode(raw, start) if start >= 0 else ({}, 0)
            if not isinstance(obj, dict):
                obj = {}
        except Exception:
            obj = {}
        mode = str(obj.get("mode") or "").lower()
        if mode not in ("task", "chat", "exit"):
            return {"mode": "chat", "answer": raw.strip()[:400] or "I didn't understand that."}
        return obj

    def _confirm_goal(self, goal: str) -> bool:
        """Ask for a spoken yes before running a hands-free task."""
        self.say(f'Should I run: {goal}? Say "yes" to confirm.')
        audio = self._record_auto(quick=True)
        if audio is None or audio.size == 0:
            print("[voice] (no confirmation heard)", flush=True)
            return False
        resp = self.transcribe(audio).lower().strip()
        if not resp:
            return False
        print(f"\033[93m[you]\033[0m {resp}", flush=True)
        words = {w.strip(".,!?;:") for w in resp.split()}
        first = resp.split()[0].strip(".,!?;:") if resp.split() else ""
        yes_cue = bool(words & _YES_WORDS) or any(p in resp for p in _YES_PHRASES)
        # Approval requires BOTH an explicit affirmative cue in the transcript
        # AND the model's agreement: prose like "the assistant will approve"
        # can't pass without a yes-word, and "okay, no, cancel that" can't
        # pass on a stray affirmative the model reads as a refusal.
        try:
            raw = call_llm(
                provider=self.provider, model=self.model,
                messages=[{"role": "user", "content":
                           f'The assistant asked "Should I run: {goal}?" '
                           f'The user replied: "{resp}". Did they approve running it?'}],
                system_prompt='You judge whether a spoken reply approves or declines a proposed action. '
                              'Replies can mix words ("okay, no, cancel that" is a refusal; '
                              '"yes, stop the music" is an approval). '
                              'Reply with STRICTLY ONE JSON object: {"approve": true} or {"approve": false}')
            start = raw.find("{")
            if start < 0:
                raise ValueError("empty verdict")
            obj, _ = json.JSONDecoder().raw_decode(raw, start)
            llm_ok = bool(isinstance(obj, dict) and obj.get("approve") is True)
        except Exception:
            # No usable model verdict → strictest rule: refusals, deferrals
            # and anything ambiguous decline; approval needs a leading yes.
            if words & (_NO_WORDS | _DEFER_WORDS) or any(p in resp for p in _DEFER_PHRASES):
                return False
            return first in _YES_WORDS or any(resp.startswith(p) for p in _YES_PHRASES)
        return llm_ok and yes_cue

    def run_task(self, goal: str) -> dict[str, Any]:
        record_dir = None
        if self.record:
            slug = "".join(c if c.isalnum() else "-" for c in goal.lower())[:40].strip("-")
            record_dir = Path.home() / ".mac-cua" / "datasets" / f"{int(time.time())}-voice-{slug}"
        return run_agent_task(
            goal,
            provider=self.provider,
            model=self.model,
            vision=self.vision,
            max_steps=self.max_steps,
            record_dir=record_dir,
        )

    def handle_utterance(self, text: str, *, confirm_task: Any = None) -> bool:
        """Route + act on one utterance. Returns False when the session should end."""
        print(f"\033[93m[you]\033[0m {text}", flush=True)
        r = self.route(text)
        mode = r.get("mode")
        if mode == "exit":
            self.say("Goodbye.")
            return False
        if mode == "task":
            goal = str(r.get("goal") or text).strip()
            if confirm_task is not None and not confirm_task(goal):
                self.say("Okay, skipped that.")
                # Keep the declined proposal in history so a later "actually,
                # do that" can still resolve what "that" was.
                self.history.append({"role": "user", "content": text})
                self.history.append({"role": "assistant", "content":
                                     f"[declined task: {goal}]"})
                return True
            self.say("On it.")
            res = self.run_task(goal)
            # The pilot converts SIGINT into a graceful "interrupted" result
            # and restores the default handler — so Ctrl+C must also end the
            # voice session, not quietly resume listening.
            if res.get("stop_reason") == "interrupted":
                self.say("Stopped.")
                return False
            if res.get("ok"):
                reply = str(res.get("summary") or "Done.").strip()
                self.say(reply[:500] if reply else "Done.")
            else:
                self.say(f"I couldn't finish that — stopped because: {res.get('stop_reason', 'unknown')}.")
            self.history.append({"role": "user", "content": text})
            self.history.append({"role": "assistant", "content":
                                 f"[ran task: {goal}] -> {'ok' if res.get('ok') else res.get('stop_reason')}"})
            return True
        answer = str(r.get("answer") or "I don't have an answer for that.").strip()
        self.say(answer)
        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": answer})
        return True

    # ---------- main loop ----------

    def serve(self, ptt: bool = False) -> int:
        self.say("Voice assistant ready. Talk to me.")
        # Push-to-talk is already an explicit operator action; hands-free needs
        # a spoken confirmation before any task touches the desktop.
        confirm = self._confirm_goal if (not ptt and self.confirm_tasks) else None
        while True:
            try:
                audio = self._record_push_to_talk() if ptt else self._record_auto()
            except MicUnavailable as e:
                print(f"[voice] {e}", file=sys.stderr)
                self.say("I can't reach the microphone — stopping.")
                return 2
            except KeyboardInterrupt:
                break
            if audio is None or audio.size == 0:
                continue
            text = self.transcribe(audio)
            if not text:
                print("[voice] (nothing heard)", flush=True)
                continue
            try:
                if not self.handle_utterance(text, confirm_task=confirm):
                    break
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"[voice] utterance failed: {e}", file=sys.stderr)
                self.say("Something went wrong on that one.")
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="mac-cua voice assistant (mic -> agent -> spoken replies)")
    ap.add_argument("--ptt", action="store_true", help="Push-to-talk (Enter toggles recording) instead of auto-VAD")
    ap.add_argument("--text", default=None, help="Process one typed utterance and exit (no mic)")
    ap.add_argument("--voice", default="Samantha", help="macOS `say` voice (see: say -v '?')")
    ap.add_argument("--whisper", default=DEFAULT_WHISPER, help="mlx-whisper HF repo")
    ap.add_argument("--provider", default="auto",
                    choices=["auto", "deepseek", "gemini", "anthropic", "openrouter", "openai", "ollama"])
    ap.add_argument("--model", default=None, help="LLM model for the router and pilot")
    ap.add_argument("--vision", action="store_true", help="Attach screenshots to pilot LLM calls")
    ap.add_argument("--max-steps", type=int, default=50)
    ap.add_argument("--record", action="store_true", help="Record each task run into ~/.mac-cua/datasets")
    ap.add_argument("--no-speak", action="store_true", help="Print replies instead of speaking them")
    ap.add_argument("--no-confirm", action="store_true",
                    help="Run hands-free tasks without a spoken confirmation (less safe)")
    args = ap.parse_args()

    va = VoiceAssistant(
        whisper_repo=args.whisper,
        voice=args.voice,
        provider=args.provider,
        model=args.model,
        vision=args.vision,
        max_steps=args.max_steps,
        record=args.record,
        speak=not args.no_speak,
        confirm_tasks=not args.no_confirm,
    )
    if args.text is not None:
        return 0 if va.handle_utterance(args.text) else 0
    return va.serve(ptt=args.ptt)


if __name__ == "__main__":
    raise SystemExit(main())
