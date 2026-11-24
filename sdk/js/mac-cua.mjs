/**
 * Zero-dependency Node.js ESM SDK for mac-cua (Apple Silicon ANE-Fuse Computer Use).
 *
 * Usage:
 *   import { MacCUA } from "./sdk/js/mac-cua.mjs";
 *   const mac = new MacCUA();
 *   await mac.connect();
 *   const obs = await mac.observe({ mode: "fast" });
 *   await mac.click({ ref: "u5" });
 *   await mac.close();
 */

import fs from "node:fs";
import net from "node:net";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const DAEMON_BIN = path.resolve(__dirname, "../../bin/mac-cua-daemon");
const DEFAULT_SOCKET = process.env.MAC_CUA_SOCKET || "/tmp/mac-cua.sock";

export class MacCUA {
  constructor({ socketPath = DEFAULT_SOCKET, autoStart = true, rpcTimeoutMs = 30000 } = {}) {
    this.socketPath = socketPath;
    this.autoStart = autoStart;
    this.rpcTimeoutMs = rpcTimeoutMs;
    this.sock = null;
    this.seq = 0;
    this.buf = "";
    this.pending = new Map();
  }

  async _canConnect() {
    if (!fs.existsSync(this.socketPath)) return false;
    return new Promise((resolve) => {
      const s = net.createConnection(this.socketPath);
      s.once("connect", () => { s.destroy(); resolve(true); });
      s.once("error", () => { s.destroy(); resolve(false); });
    });
  }

  async ensureDaemon(timeoutMs = 45000) {
    if (await this._canConnect()) return;
    if (!fs.existsSync(DAEMON_BIN)) {
      throw new Error(`mac-cua-daemon not found at ${DAEMON_BIN}`);
    }
    const child = spawn(DAEMON_BIN, ["--socket", this.socketPath], {
      detached: true,
      stdio: "ignore",
      env: { ...process.env, MAC_CUA_SOCKET: this.socketPath },
    });
    child.unref();
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      if (await this._canConnect()) return;
      await new Promise((r) => setTimeout(r, 50));
    }
    throw new Error(`Timed out waiting for mac-cua-daemon on ${this.socketPath}`);
  }

  async connect() {
    if (this.sock) return;
    if (this.autoStart) await this.ensureDaemon();
    await new Promise((resolve, reject) => {
      const s = net.createConnection(this.socketPath);
      s.once("connect", () => {
        this.sock = s;
        resolve();
      });
      s.once("error", reject);
      s.on("data", (chunk) => {
        this.buf += chunk.toString("utf8");
        let idx;
        while ((idx = this.buf.indexOf("\n")) !== -1) {
          const line = this.buf.slice(0, idx).trim();
          this.buf = this.buf.slice(idx + 1);
          if (!line) continue;
          let msg;
          try { msg = JSON.parse(line); } catch { continue; }
          const cb = this.pending.get(msg.id);
          if (!cb) continue;
          this.pending.delete(msg.id);
          if (msg.error) cb.reject(new Error(msg.error.message || JSON.stringify(msg.error)));
          else cb.resolve(msg.result);
        }
      });
      s.on("close", () => {
        this.sock = null;
        for (const [, cb] of this.pending) cb.reject(new Error("mac-cua-daemon disconnected"));
        this.pending.clear();
      });
    });
  }

  async rpc(method, params = {}, timeoutMs = this.rpcTimeoutMs) {
    if (!this.sock) await this.connect();
    const id = ++this.seq;
    return new Promise((resolve, reject) => {
      const timer = timeoutMs > 0
        ? setTimeout(() => {
            if (this.pending.delete(id)) {
              reject(new Error(`mac-cua rpc '${method}' timed out after ${timeoutMs}ms`));
            }
          }, timeoutMs)
        : null;
      const wrap = (fn) => (v) => { if (timer) clearTimeout(timer); fn(v); };
      this.pending.set(id, { resolve: wrap(resolve), reject: wrap(reject) });
      this.sock.write(JSON.stringify({ jsonrpc: "2.0", id, method, params }) + "\n");
    });
  }

  async close() {
    if (this.sock) {
      this.sock.end();
      this.sock = null;
    }
  }

  ping() { return this.rpc("ping"); }
  status() { return this.rpc("status"); }
  setGrid(opts = {}) { return this.rpc("set_grid", opts); }
  setDisplay(displayIndex = 0) { return this.rpc("set_display", { display_index: displayIndex }); }
  recordStart(opts = {}) { return this.rpc("record_start", opts); }
  recordStop() { return this.rpc("record_stop"); }
  recordStatus() { return this.rpc("record_status"); }
  recordList(opts = {}) { return this.rpc("record_list", opts); }
  observe(opts = {}) { return this.rpc("observe", opts); }
  apps(filter) { return this.rpc("apps", filter ? { filter } : {}); }
  focus(app, { launch = false } = {}) { return this.rpc("focus", { app, launch }); }
  move(opts) { return this.rpc("move", opts); }
  click(opts) { return this.rpc("click", opts); }
  clickAndVerify(opts) { return this.rpc("click_and_verify", opts); }
  teachIcon(opts) { return this.rpc("teach_icon", opts); }
  listCustomIcons() { return this.rpc("list_custom_icons"); }
  deleteCustomIcon(opts) { return this.rpc("delete_custom_icon", opts); }
  doubleClick(opts) { return this.rpc("click", { clicks: 2, use_ax: false, ...opts }); }
  rightClick(opts) { return this.rpc("click", { button: "right", use_ax: false, ...opts }); }
  mouseDown(opts = {}) { return this.rpc("mouse_down", opts); }
  mouseUp(opts = {}) { return this.rpc("mouse_up", opts); }
  drag(opts) { return this.rpc("drag", opts); }
  scroll(opts = {}) { return this.rpc("scroll", opts); }
  type(text, opts = {}) { return this.rpc("type", { text, ...opts }); }
  key(combo) { return this.rpc("key", { combo }); }
  keyDown(key, modifiers) { return this.rpc("key_down", { key, ...(modifiers ? { modifiers } : {}) }); }
  keyUp(key, modifiers) { return this.rpc("key_up", { key, ...(modifiers ? { modifiers } : {}) }); }
  clipboardGet() { return this.rpc("clipboard", { action: "get" }); }
  clipboardSet(text) { return this.rpc("clipboard", { action: "set", text }); }
  screenshot(opts = {}) { return this.rpc("screenshot", opts); }
  waitForChange(opts = {}) { return this.rpc("wait_for_change", opts); }
  batch(actions, { stopOnError = true } = {}) { return this.rpc("batch", { actions, stop_on_error: stopOnError }); }
  clearCache() { return this.rpc("clear_cache"); }
  triggerKillSwitch(reason = "manual JS SDK trigger") { return this.rpc("trigger_kill_switch", { reason }); }
  resetKillSwitch() { return this.rpc("reset_kill_switch"); }
  shutdown() { return this.rpc("shutdown"); }
}
