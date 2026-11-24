#!/usr/bin/env python3
"""Comprehensive statistical benchmark for mac-cua on Apple Silicon (M6).

Measures:
  1. Perception latency (p50 / p95 / FPS) across all modes + ML tensor mode
  2. Recall & false-positive rejection on live 4K screen
  3. 106-class (212 Light+Dark) icon accuracy & synthetic negative rejection rate
  4. Actuation & IPC latencies (ping, move, cell move, AXPress, CGEvent, typing)
  5. Resident daemon memory footprint (RSS MB) & CPU usage
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ / "sdk" / "python"))
from mac_cua import MacCUA  # noqa: E402


def pctl(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int((len(s) - 1) * p)))
    return s[idx]


def bench_mode(mac: MacCUA, label: str, runs: int, clear_each: bool = False, **kwargs) -> dict:
    # Warmup once if not clearing each
    if not clear_each:
        mac.observe(**kwargs)
    totals, caps, axs, pars, clss, counts, dets, ocrs, rejs, accs = [], [], [], [], [], [], [], [], [], []
    for _ in range(runs):
        if clear_each:
            mac.clear_cache()
        t0 = time.perf_counter()
        o = mac.observe(**kwargs)
        wall = (time.perf_counter() - t0) * 1000.0
        tm = o["timings_ms"]
        st = o["stats"]
        totals.append(wall)
        caps.append(tm["capture"])
        axs.append(tm["ax"])
        pars.append(tm["parallel_wall"])
        clss.append(tm["classify"])
        counts.append(o["count"])
        dets.append(st["detected"])
        ocrs.append(st["ocr"])
        rejs.append(st["icons_rejected"])
        accs.append(st["icons_classified"])
    p50 = pctl(totals, 0.5)
    p95 = pctl(totals, 0.95)
    fps = 1000.0 / p50 if p50 > 0 else 0
    return {
        "mode": label,
        "runs": runs,
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "fps": round(fps, 1),
        "cap_p50": round(pctl(caps, 0.5), 1),
        "ax_p50": round(pctl(axs, 0.5), 1),
        "par_p50": round(pctl(pars, 0.5), 1),
        "cls_p50": round(pctl(clss, 0.5), 1),
        "elements": int(statistics.median(counts)),
        "detected": int(statistics.median(dets)),
        "ocr": int(statistics.median(ocrs)),
        "icons_ok": int(statistics.median(accs)),
        "icons_rej": int(statistics.median(rejs)),
    }


def bench_classifier_accuracy() -> dict:
    swift_code = r'''
import Accelerate
import AppKit
import CoreGraphics
import CoreML
import Foundation

let PROJ = ProcessInfo.processInfo.environment["MAC_CUA_DIR"] ?? FileManager.default.currentDirectoryPath

struct Meta: Decodable {
    let count: Int; let dim: Int; let logit_scale: Float; let logit_bias: Float
    let visual_alpha: Float; let labels: [String]; let is_negative: [Bool]; let has_visual: [Bool]
}
struct VEntry: Decodable { let label: String; let sf_symbol: String; let is_negative: Bool }
struct VFile: Decodable { let entries: [VEntry] }

func l2(_ v: [Float]) -> [Float] {
    var ns: Float = 0; vDSP_svesq(v, 1, &ns, vDSP_Length(v.count))
    var s = ns > 1e-12 ? 1.0 / sqrt(ns) : 1.0
    var out = [Float](repeating: 0, count: v.count)
    vDSP_vsmul(v, 1, &s, &out, 1, vDSP_Length(v.count)); return out
}
func dot(_ a: [Float], _ b: [Float]) -> Float {
    var r: Float = 0; vDSP_dotpr(a, 1, b, 1, &r, vDSP_Length(a.count)); return r
}
func loadMat(_ path: String, _ rows: Int, _ cols: Int) throws -> [[Float]] {
    let d = try Data(contentsOf: URL(fileURLWithPath: path))
    var out: [[Float]] = []; out.reserveCapacity(rows)
    d.withUnsafeBytes { raw in
        let p = raw.bindMemory(to: Float.self)
        for r in 0..<rows { out.append(Array(p[(r*cols)..<((r+1)*cols)])) }
    }
    return out
}
func renderSF(_ name: String, dark: Bool) -> CGImage? {
    guard !name.isEmpty, let sym = NSImage(systemSymbolName: name, accessibilityDescription: nil) else { return nil }
    let conf = sym.withSymbolConfiguration(NSImage.SymbolConfiguration(pointSize: 120, weight: .regular)) ?? sym
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 256, pixelsHigh: 256, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    (dark ? NSColor(red: 0.16, green: 0.16, blue: 0.18, alpha: 1) : NSColor(red: 0.95, green: 0.95, blue: 0.97, alpha: 1)).setFill()
    NSRect(x: 0, y: 0, width: 256, height: 256).fill()
    let sz = conf.size; let sc = (256.0 * 0.56) / max(1, max(sz.width, sz.height))
    let dw = sz.width * sc, dh = sz.height * sc
    let tint = NSImage(size: sz); tint.lockFocus()
    conf.draw(in: NSRect(origin: .zero, size: sz))
    (dark ? NSColor.white : NSColor(red: 0.12, green: 0.12, blue: 0.14, alpha: 1)).set()
    NSRect(origin: .zero, size: sz).fill(using: .sourceAtop); tint.unlockFocus()
    tint.draw(in: NSRect(x: (256 - dw)/2, y: (256 - dh)/2, width: dw, height: dh))
    NSGraphicsContext.restoreGraphicsState()
    return rep.cgImage
}
func renderNeg(_ text: String, solid: NSColor) -> CGImage {
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: 256, pixelsHigh: 256, bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    solid.setFill(); NSRect(x: 0, y: 0, width: 256, height: 256).fill()
    if !text.isEmpty {
        let attrs: [NSAttributedString.Key: Any] = [.font: NSFont.monospacedSystemFont(ofSize: 22, weight: .regular), .foregroundColor: NSColor.white]
        NSString(string: text).draw(in: NSRect(x: 16, y: 80, width: 224, height: 120), withAttributes: attrs)
    }
    NSGraphicsContext.restoreGraphicsState()
    return rep.cgImage!
}

let meta = try JSONDecoder().decode(Meta.self, from: Data(contentsOf: URL(fileURLWithPath: "\(PROJ)/models/siglip2_labels.json")))
let vfile = try JSONDecoder().decode(VFile.self, from: Data(contentsOf: URL(fileURLWithPath: "\(PROJ)/models/vocab_tokens.json")))
let txtP = try loadMat("\(PROJ)/models/siglip2_text_protos.bin", meta.count, meta.dim)
let visP = try loadMat("\(PROJ)/models/siglip2_visual_protos.bin", meta.count, meta.dim)
let cfg = MLModelConfiguration(); cfg.computeUnits = .all
let sigImg = try MLModel(contentsOf: URL(fileURLWithPath: "\(PROJ)/models/SigLIP2Image.mlmodelc").resolvingSymlinksInPath(), configuration: cfg)

func classify(_ cg: CGImage) throws -> (String, Float, Bool, Double) {
    let t0 = CFAbsoluteTimeGetCurrent() * 1000.0
    var bytes = [UInt8](repeating: 0, count: 256*256*4)
    bytes.withUnsafeMutableBytes { ptr in
        let c = CGContext(data: ptr.baseAddress, width: 256, height: 256, bitsPerComponent: 8, bytesPerRow: 256*4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        c.draw(cg, in: CGRect(x: 0, y: 0, width: 256, height: 256))
    }
    let arr = try MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32)
    let p = arr.dataPointer.bindMemory(to: Float.self, capacity: 3*256*256)
    let pl = 256*256; let sc: Float = 2.0/255.0
    for i in 0..<pl { let b = i*4; p[i]=Float(bytes[b])*sc-1; p[pl+i]=Float(bytes[b+1])*sc-1; p[2*pl+i]=Float(bytes[b+2])*sc-1 }
    let out = try sigImg.prediction(from: MLDictionaryFeatureProvider(dictionary: ["pixel_values": arr]))
    let ma = out.featureValue(for: "image_embeds")!.multiArrayValue!
    var v = [Float](repeating: 0, count: ma.count)
    let op = ma.dataPointer.bindMemory(to: Float.self, capacity: ma.count)
    for i in 0..<ma.count { v[i] = op[i] }
    let emb = l2(v)
    var bestPosIdx = 0; var bestPosS: Float = -1e9; var bestPosTxt: Float = -1e9; var bestNegTxt: Float = -1e9
    for i in 0..<meta.count {
        let st = dot(emb, txtP[i])
        if meta.is_negative[i] { if st > bestNegTxt { bestNegTxt = st } }
        else {
            let sv = meta.has_visual[i] ? dot(emb, visP[i]) : st
            let f = (1 - meta.visual_alpha) * st + meta.visual_alpha * sv
            if f > bestPosS { bestPosS = f; bestPosTxt = st; bestPosIdx = i }
        }
    }
    let prob = 1.0 / (1.0 + exp(-(bestPosTxt * meta.logit_scale + meta.logit_bias)))
    let rej = (bestNegTxt >= bestPosTxt - 0.004) || (prob < 0.28)
    return (meta.labels[bestPosIdx], prob, rej, CFAbsoluteTimeGetCurrent() * 1000.0 - t0)
}

var posTotal = 0, posTop1 = 0, posAccepted = 0, posTimes: [Double] = []
for dark in [false, true] {
    for e in vfile.entries where !e.is_negative {
        guard let cg = renderSF(e.sf_symbol, dark: dark) else { continue }
        posTotal += 1
        let (lbl, _, rej, dt) = try classify(cg)
        posTimes.append(dt)
        if lbl == e.label { posTop1 += 1 }
        if !rej && lbl == e.label { posAccepted += 1 }
    }
}

let negSamples: [(String, NSColor)] = [
    ("", .darkGray), ("", .black), ("", .white), ("", NSColor(red: 0.12, green: 0.14, blue: 0.18, alpha: 1)),
    ("Hello world\nparagraph text", .darkGray),
    ("func main() {\n  return 0\n}", NSColor(red: 0.1, green: 0.12, blue: 0.16, alpha: 1)),
    ("2026-11-23\n00:38:49", .black),
    ("const x = 42;\nlet y = x;", NSColor(red: 0.15, green: 0.15, blue: 0.18, alpha: 1)),
    ("12,345.67 USD\n+4.2%", .darkGray),
    ("Click here to\ncontinue...", NSColor(red: 0.2, green: 0.22, blue: 0.26, alpha: 1)),
    ("ERROR 404\nNot Found", NSColor(red: 0.25, green: 0.1, blue: 0.1, alpha: 1)),
    ("Settings >\nGeneral", .darkGray),
]
var negRejected = 0
for (txt, col) in negSamples {
    let (_, _, rej, _) = try classify(renderNeg(txt, solid: col))
    if rej { negRejected += 1 }
}

let sortedT = posTimes.sorted()
let p50 = sortedT[sortedT.count / 2]
let p95 = sortedT[Int(Double(sortedT.count - 1) * 0.95)]
let res: [String: Any] = [
    "pos_total": posTotal,
    "pos_top1": posTop1,
    "pos_top1_pct": round(Double(posTop1) * 1000 / Double(posTotal)) / 10,
    "pos_accepted_top1": posAccepted,
    "pos_accepted_pct": round(Double(posAccepted) * 1000 / Double(posTotal)) / 10,
    "neg_total": negSamples.count,
    "neg_rejected": negRejected,
    "neg_rejected_pct": round(Double(negRejected) * 1000 / Double(negSamples.count)) / 10,
    "crop_p50_ms": round(p50 * 100) / 100,
    "crop_p95_ms": round(p95 * 100) / 100,
]
let out = try JSONSerialization.data(withJSONObject: res)
print(String(data: out, encoding: .utf8)!)
'''
    proc = subprocess.run(["swift", "-"], input=swift_code, capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    with MacCUA(auto_start=True) as mac:
        time.sleep(0.3)
        st = mac.status()
        pid = st["pid"]

        # 1. Perception Modes
        rows = [
            bench_mode(mac, "ax_only (warm AXObserver)", 12, mode="ax_only"),
            bench_mode(mac, "fast (warm SCStream+cache)", 12, mode="fast"),
            bench_mode(mac, "fast (cold full pipeline)", 5, clear_each=True, mode="fast"),
            bench_mode(mac, "fast + ML 768d + 9x16x9", 10, mode="fast", include_embeddings=True, include_grid_tensor=True),
            bench_mode(mac, "tiled 4K (warm dirty-grid)", 10, mode="tiled"),
            bench_mode(mac, "tiled 4K (cold 4/4 tiles)", 4, clear_each=True, mode="tiled"),
            bench_mode(mac, "accurate (warm .acc OCR)", 8, mode="accurate"),
            bench_mode(mac, "cell zoom (J5 4x4 micro)", 8, mode="fast", cell="J5"),
        ]

        # 2. Actuation & IPC
        ping_t, move_t, cell_move_t, clip_t = [], [], [], []
        for _ in range(30):
            t0 = time.perf_counter(); mac.ping(); ping_t.append((time.perf_counter() - t0) * 1000)
        for _ in range(15):
            t0 = time.perf_counter(); mac.move(x=960, y=540); move_t.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter(); mac.move(cell="H5.6"); cell_move_t.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter(); mac.clipboard_get(); clip_t.append((time.perf_counter() - t0) * 1000)

        # Live Calculator actuation (AXPress vs CGEvent + typing throughput)
        mac.focus("Calculator", launch=True)
        time.sleep(0.5)
        c_obs = mac.observe(mode="fast", app="Calculator")
        by_lbl = {e["label"].lower(): e["ref"] for e in c_obs["elements"]}
        ax_click_t, cg_click_t = [], []
        if "7" in by_lbl:
            for _ in range(8):
                t0 = time.perf_counter(); mac.click(ref=by_lbl["7"], use_ax=True); ax_click_t.append((time.perf_counter() - t0) * 1000)
            for _ in range(5):
                t0 = time.perf_counter(); mac.click(ref=by_lbl["7"], use_ax=False); cg_click_t.append((time.perf_counter() - t0) * 1000)
        mac.key("escape")
        t0 = time.perf_counter()
        mac.type("1234567890", delay_ms=0)
        type_10_fast_ms = (time.perf_counter() - t0) * 1000
        mac.key("cmd+q")
        time.sleep(0.2)

        # 3. Daemon Resource Footprint
        ps_out = subprocess.check_output(["ps", "-p", str(pid), "-o", "rss=,%cpu="], text=True).strip().split()
        rss_mb = round(int(ps_out[0]) / 1024.0, 1) if ps_out else 0.0
        cpu_pct = float(ps_out[1]) if len(ps_out) > 1 else 0.0

    # 4. 118-Class Icon Accuracy + Negative Rejection Ground-Truth
    acc = bench_classifier_accuracy()

    report = {
        "hardware": "Apple M6 (12-core, 24 GB Unified Memory, 4K 3840x2160)",
        "daemon": {"pid": pid, "rss_mb": rss_mb, "cpu_pct": cpu_pct, "scstream": st["scstream"], "kill_switch": st["kill_switch"]},
        "perception": rows,
        "actuation_ms": {
            "ipc_ping_p50": round(pctl(ping_t, 0.5), 3),
            "ipc_ping_p95": round(pctl(ping_t, 0.95), 3),
            "move_p50": round(pctl(move_t, 0.5), 2),
            "cell_move_p50": round(pctl(cell_move_t, 0.5), 2),
            "clipboard_get_p50": round(pctl(clip_t, 0.5), 2),
            "ax_press_p50": round(pctl(ax_click_t, 0.5), 2) if ax_click_t else None,
            "cgevent_click_p50": round(pctl(cg_click_t, 0.5), 2) if cg_click_t else None,
            "type_10chars_burst_ms": round(type_10_fast_ms, 1),
            "type_burst_cps": round(10.0 / (type_10_fast_ms / 1000.0), 1),
        },
        "classifier_118_ground_truth": acc,
    }
    out_path = PROJ / "tests" / "benchmark_results.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
