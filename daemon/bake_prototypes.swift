import Accelerate
import AppKit
import CoreGraphics
import CoreML
import Foundation

// Bakes expanded ~106 positive UI icons (Text + Light/Dark Visual prototypes)
// plus 12 explicit negative rejection classes (Text prototypes) for SigLIP2-Base.

let PROJ = ProcessInfo.processInfo.environment["MAC_CUA_DIR"] ?? FileManager.default.currentDirectoryPath

struct VocabEntry: Decodable {
    let label: String
    let sf_symbol: String
    let is_negative: Bool
    let desc: String
    let siglip_ids: [[Int32]]
}
struct VocabFile: Decodable {
    let entries: [VocabEntry]
}

func l2Normalize(_ v: [Float]) -> [Float] {
    var normSq: Float = 0
    vDSP_svesq(v, 1, &normSq, vDSP_Length(v.count))
    let inv = normSq > 1e-12 ? (1.0 / sqrt(normSq)) : 1.0
    var out = [Float](repeating: 0, count: v.count)
    var s = inv
    vDSP_vsmul(v, 1, &s, &out, 1, vDSP_Length(v.count))
    return out
}

func extractF32(_ arr: MLMultiArray) -> [Float] {
    let n = arr.count
    var out = [Float](repeating: 0, count: n)
    let p = arr.dataPointer.bindMemory(to: Float.self, capacity: n)
    for i in 0..<n { out[i] = p[i] }
    return out
}

func renderSFSymbol(_ symbolName: String, dark: Bool, canvasSize: Int = 256) -> CGImage? {
    guard !symbolName.isEmpty, let sym = NSImage(systemSymbolName: symbolName, accessibilityDescription: nil) else { return nil }
    let cfg = NSImage.SymbolConfiguration(pointSize: 120, weight: .regular)
    let configured = sym.withSymbolConfiguration(cfg) ?? sym
    let tint: NSColor = dark ? .white : NSColor(red: 0.12, green: 0.12, blue: 0.14, alpha: 1.0)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: canvasSize, pixelsHigh: canvasSize,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    (dark ? NSColor(red: 0.16, green: 0.16, blue: 0.18, alpha: 1.0) : NSColor(red: 0.95, green: 0.95, blue: 0.97, alpha: 1.0)).setFill()
    NSRect(x: 0, y: 0, width: canvasSize, height: canvasSize).fill()
    let sz = configured.size
    let maxSide = max(sz.width, sz.height)
    let scale = maxSide > 0 ? (CGFloat(canvasSize) * 0.56) / maxSide : 1.0
    let dw = sz.width * scale, dh = sz.height * scale
    let drawRect = NSRect(x: (CGFloat(canvasSize) - dw) / 2, y: (CGFloat(canvasSize) - dh) / 2, width: dw, height: dh)
    let tinted = NSImage(size: sz)
    tinted.lockFocus()
    configured.draw(in: NSRect(origin: .zero, size: sz))
    tint.set()
    NSRect(origin: .zero, size: sz).fill(using: .sourceAtop)
    tinted.unlockFocus()
    tinted.draw(in: drawRect)
    NSGraphicsContext.restoreGraphicsState()
    return rep.cgImage
}

func makeSigLIPInput(_ img: CGImage) throws -> MLMultiArray {
    let size = 256
    var bytes = [UInt8](repeating: 0, count: size * size * 4)
    bytes.withUnsafeMutableBytes { ptr in
        let ctx = CGContext(data: ptr.baseAddress, width: size, height: size, bitsPerComponent: 8, bytesPerRow: size * 4, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        ctx.interpolationQuality = .high
        ctx.draw(img, in: CGRect(x: 0, y: 0, width: size, height: size))
    }
    let arr = try MLMultiArray(shape: [1, 3, 256, 256], dataType: .float32)
    let ptr = arr.dataPointer.bindMemory(to: Float.self, capacity: 3 * 256 * 256)
    let plane = 256 * 256
    let scale: Float = 2.0 / 255.0
    for i in 0..<plane {
        let b = i * 4
        ptr[i] = Float(bytes[b]) * scale - 1.0
        ptr[plane + i] = Float(bytes[b + 1]) * scale - 1.0
        ptr[2 * plane + i] = Float(bytes[b + 2]) * scale - 1.0
    }
    return arr
}

let vocab = try JSONDecoder().decode(VocabFile.self, from: Data(contentsOf: URL(fileURLWithPath: "\(PROJ)/models/vocab_tokens.json")))

let cfg = MLModelConfiguration(); cfg.computeUnits = .all
let sigImg = try MLModel(contentsOf: URL(fileURLWithPath: "\(PROJ)/models/SigLIP2Image.mlmodelc").resolvingSymlinksInPath(), configuration: cfg)
let sigTxt = try MLModel(contentsOf: URL(fileURLWithPath: "\(PROJ)/models/SigLIP2Text.mlmodelc").resolvingSymlinksInPath(), configuration: cfg)

var labels: [String] = []
var isNegative: [Bool] = []
var hasVisual: [Bool] = []
var txtFlat: [Float] = []
var visFlat: [Float] = []
txtFlat.reserveCapacity(vocab.entries.count * 768)
visFlat.reserveCapacity(vocab.entries.count * 768)

var renderedVisCount = 0
for e in vocab.entries {
    labels.append(e.label)
    isNegative.append(e.is_negative)

    // 1. Prompt-ensembled text prototype
    var tAvg = [Float](repeating: 0, count: 768)
    for ids in e.siglip_ids {
        let arr = try MLMultiArray(shape: [1, 64], dataType: .int32)
        let p = arr.dataPointer.bindMemory(to: Int32.self, capacity: 64)
        for i in 0..<64 { p[i] = ids[i] }
        let out = try sigTxt.prediction(from: MLDictionaryFeatureProvider(dictionary: ["input_ids": arr]))
        let v = l2Normalize(extractF32(out.featureValue(for: "text_embeds")!.multiArrayValue!))
        for j in 0..<768 { tAvg[j] += v[j] }
    }
    let tNorm = l2Normalize(tAvg)
    txtFlat.append(contentsOf: tNorm)

    // 2. Light + Dark visual prototype (for positive icons with SF symbols)
    var vAvg = [Float](repeating: 0, count: 768)
    var gotVis = false
    if !e.is_negative && !e.sf_symbol.isEmpty {
        for dark in [false, true] {
            if let cg = renderSFSymbol(e.sf_symbol, dark: dark) {
                gotVis = true
                let inp = try makeSigLIPInput(cg)
                let out = try sigImg.prediction(from: MLDictionaryFeatureProvider(dictionary: ["pixel_values": inp]))
                let v = l2Normalize(extractF32(out.featureValue(for: "image_embeds")!.multiArrayValue!))
                for j in 0..<768 { vAvg[j] += v[j] }
            }
        }
    }
    hasVisual.append(gotVis)
    if gotVis {
        renderedVisCount += 1
        visFlat.append(contentsOf: l2Normalize(vAvg))
    } else {
        // Fallback to text embedding so dot product stays well-defined
        visFlat.append(contentsOf: tNorm)
    }
}

let txtData = txtFlat.withUnsafeBufferPointer { Data(buffer: $0) }
let visData = visFlat.withUnsafeBufferPointer { Data(buffer: $0) }
try txtData.write(to: URL(fileURLWithPath: "\(PROJ)/models/siglip2_text_protos.bin"))
try visData.write(to: URL(fileURLWithPath: "\(PROJ)/models/siglip2_visual_protos.bin"))

let meta: [String: Any] = [
    "count": labels.count,
    "dim": 768,
    "logit_scale": 112.90117645263672,
    "logit_bias": -16.77180290222168,
    "visual_alpha": 0.35,
    "labels": labels,
    "is_negative": isNegative,
    "has_visual": hasVisual,
]
let metaData = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
try metaData.write(to: URL(fileURLWithPath: "\(PROJ)/models/siglip2_labels.json"))
print("Baked \(labels.count) classes (\(renderedVisCount) with Light+Dark visual prototypes, \(isNegative.filter { $0 }.count) negative rejection classes) -> \(txtData.count / 1024) KB")
