import Darwin
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Streaming configuration and errors

public struct Qwen4MoEStreamingConfig: Sendable, Equatable {
    public let modelDirectory: URL
    public let expertCacheSlots: Int

    public init(modelDirectory: URL, expertCacheSlots: Int) {
        self.modelDirectory = modelDirectory.standardizedFileURL
        self.expertCacheSlots = expertCacheSlots
    }
}

public struct Qwen4StreamingStats: Sendable, Equatable {
    public let totalRequests: Int
    public let cacheHits: Int
    public let cacheMisses: Int
    public let bytesRead: UInt64
    public let ioNanoseconds: UInt64
    public let priorReaderSyncs: Int
    public let pleIoNanoseconds: UInt64
    public let residentSlotBytes: UInt64

    public var hitRate: Double {
        totalRequests > 0 ? Double(cacheHits) / Double(totalRequests) : 0
    }
}

public enum Qwen4MoEStreamingError: LocalizedError, Equatable {
    case invalidSafetensorsHeader(String)
    case missingTensor(String)
    case unsupportedTensorFormat(String)
    case invalidConfiguration(String)
    case zeroCopyAliasingFailed
    case shortRead(String)
    case ioError(path: String, errno: Int32)
    case unexpectedResidentWeights(Int)

    public var errorDescription: String? {
        switch self {
        case .invalidSafetensorsHeader(let detail):
            return "Invalid Qwen4 safetensors header: \(detail)"
        case .missingTensor(let key):
            return "Missing Qwen4 streamed tensor in checkpoint: \(key)"
        case .unsupportedTensorFormat(let detail):
            return "Unsupported Qwen4 streamed tensor format: \(detail)"
        case .invalidConfiguration(let detail):
            return "Invalid Qwen4 SSD streaming configuration: \(detail)"
        case .zeroCopyAliasingFailed:
            return "Qwen4 zero-copy slot buffer aliasing check failed."
        case .shortRead(let detail):
            return "Unexpected EOF while reading Qwen4 weights from SSD: \(detail)"
        case .ioError(let path, let code):
            return "Qwen4 SSD read failed for \(path) (errno \(code)): \(String(cString: strerror(code)))"
        case .unexpectedResidentWeights(let count):
            return "Fail-closed guard: \(count) resident Qwen4 expert/n-gram tensor(s) bypassed excludedCheckpointNamespaces."
        }
    }
}

// MARK: - Safetensors metadata index

private struct Qwen4SliceMeta: Sendable {
    let shardIndex: Int
    let baseFileOffset: UInt64
    let perRowBytes: UInt64
}

private struct Qwen4ProjectionMeta: Sendable {
    let outputDims: Int
    let packedCols: Int
    let groupCols: Int
    let bits: Int
    let groupSize: Int
    let scalesDType: DType
    let weight: Qwen4SliceMeta
    let scales: Qwen4SliceMeta
    let biases: Qwen4SliceMeta

    var perExpertTotalBytes: UInt64 {
        weight.perRowBytes + scales.perRowBytes + biases.perRowBytes
    }
}

private struct Qwen4LayerExpertsMeta: Sendable {
    let gate: Qwen4ProjectionMeta
    let up: Qwen4ProjectionMeta
    let down: Qwen4ProjectionMeta

    var perExpertTotalBytes: UInt64 {
        gate.perExpertTotalBytes + up.perExpertTotalBytes + down.perExpertTotalBytes
    }
}

private enum Qwen4NGramHeadStorage: Sendable {
    case quantized(
        packedCols: Int,
        groupCols: Int,
        bits: Int,
        groupSize: Int,
        scalesDType: DType,
        weight: Qwen4SliceMeta,
        scales: Qwen4SliceMeta,
        biases: Qwen4SliceMeta)
    case dense(
        weightDType: DType,
        weight: Qwen4SliceMeta)
}

private struct Qwen4NGramHeadMeta: Sendable {
    let vocabSize: Int
    let headDim: Int
    let storage: Qwen4NGramHeadStorage
}

private struct Qwen4VisionTensorMeta: Sendable {
    let canonicalKey: String
    let shardIndex: Int
    let fileOffset: UInt64
    let byteLength: UInt64
    let dtype: DType
    let shape: [Int]
}

private struct Qwen4SafetensorsIndex {
    let shardURLs: [URL]
    let expertLayers: [Qwen4LayerExpertsMeta]
    let pleLayers: [Int: [Qwen4NGramHeadMeta]]
    let visionTensors: [Qwen4VisionTensorMeta]

    private struct RawTensorMeta {
        let shardIndex: Int
        let dataStart: UInt64
        let byteOffset: UInt64
        let byteLength: UInt64
        let dtype: String
        let shape: [Int]
    }

    private static let keyPrefixes = [
        "model.",
        "model.language_model.",
        "language_model.model.",
        "language_model.",
        "",
    ]

    private static let visionPrefixes = [
        "model.vision_tower.",
        "model.visual.",
        "visual.",
        "vision_tower.",
    ]

    static func parse(
        modelDirectory: URL,
        textConfig: Qwen4MoETextConfiguration
    ) throws -> Qwen4SafetensorsIndex {
        let fm = FileManager.default
        let indexURL = modelDirectory.appendingPathComponent("model.safetensors.index.json")
        let shardNames: [String]
        if fm.fileExists(atPath: indexURL.path) {
            struct WeightIndex: Decodable {
                let weight_map: [String: String]
            }
            let data = try Data(contentsOf: indexURL)
            let decoded = try JSONDecoder().decode(WeightIndex.self, from: data)
            shardNames = Array(Set(decoded.weight_map.values)).sorted()
        } else {
            shardNames = try fm.contentsOfDirectory(atPath: modelDirectory.path)
                .filter { $0.hasSuffix(".safetensors") }
                .sorted()
        }
        guard !shardNames.isEmpty else {
            throw Qwen4MoEStreamingError.invalidSafetensorsHeader(
                "No .safetensors files in \(modelDirectory.path)")
        }

        let shardURLs = shardNames.map { modelDirectory.appendingPathComponent($0) }
        var tensors: [String: RawTensorMeta] = [:]

        for (shardIndex, url) in shardURLs.enumerated() {
            let fh = try FileHandle(forReadingFrom: url)
            defer { try? fh.close() }
            guard let lenData = try fh.read(upToCount: 8), lenData.count == 8 else {
                throw Qwen4MoEStreamingError.invalidSafetensorsHeader(
                    "Truncated header in \(url.lastPathComponent)")
            }
            let headerLen = lenData.withUnsafeBytes {
                $0.loadUnaligned(as: UInt64.self)
            }.littleEndian
            guard headerLen > 0, headerLen <= 512 * 1024 * 1024,
                  let headerData = try fh.read(upToCount: Int(headerLen)),
                  headerData.count == Int(headerLen),
                  let json = try JSONSerialization.jsonObject(with: headerData) as? [String: Any]
            else {
                throw Qwen4MoEStreamingError.invalidSafetensorsHeader(
                    "Malformed header JSON in \(url.lastPathComponent)")
            }
            let dataStart = 8 + headerLen
            for (key, value) in json where key != "__metadata__" {
                guard let dict = value as? [String: Any],
                      let dtype = dict["dtype"] as? String,
                      let shape = dict["shape"] as? [Int],
                      let offsets = dict["data_offsets"] as? [NSNumber],
                      offsets.count == 2
                else { continue }
                let begin = offsets[0].uint64Value
                let end = offsets[1].uint64Value
                guard end >= begin else {
                    throw Qwen4MoEStreamingError.invalidSafetensorsHeader(
                        "Negative offset span for \(key)")
                }
                tensors[key] = RawTensorMeta(
                    shardIndex: shardIndex,
                    dataStart: dataStart,
                    byteOffset: begin,
                    byteLength: end - begin,
                    dtype: dtype,
                    shape: shape)
            }
        }

        func lookup(_ suffix: String) -> RawTensorMeta? {
            for prefix in Self.keyPrefixes {
                if let found = tensors[prefix + suffix] {
                    return found
                }
            }
            return nil
        }

        func floatDType(_ raw: String, context: String) throws -> (DType, Int) {
            switch raw {
            case "BF16": return (.bfloat16, 2)
            case "F16": return (.float16, 2)
            case "F32": return (.float32, 4)
            default:
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(context) has unsupported dtype \(raw)")
            }
        }

        func inferAffineParams(
            inputDims: Int,
            packedCols: Int,
            groupCols: Int,
            context: String
        ) throws -> (bits: Int, groupSize: Int) {
            guard inputDims > 0, packedCols > 0, groupCols > 0 else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(context) has non-positive quantization dimensions")
            }
            let bitsNumerator = packedCols * 32
            guard bitsNumerator % inputDims == 0 else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(context): packedCols \(packedCols) incompatible with inputDims \(inputDims)")
            }
            let bits = bitsNumerator / inputDims
            guard [2, 3, 4, 5, 6, 8].contains(bits) else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(context): unsupported affine bit width \(bits)")
            }
            guard inputDims % groupCols == 0 else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(context): groupCols \(groupCols) incompatible with inputDims \(inputDims)")
            }
            let groupSize = inputDims / groupCols
            guard [32, 64, 128].contains(groupSize) else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(context): unsupported affine group size \(groupSize)")
            }
            return (bits, groupSize)
        }

        func parseProjection(
            layer: Int,
            name: String,
            inputDims: Int,
            outputDims: Int
        ) throws -> Qwen4ProjectionMeta {
            let base = "layers.\(layer).mlp.switch_mlp.\(name)"
            guard let wMeta = lookup("\(base).weight") else {
                throw Qwen4MoEStreamingError.missingTensor("model.\(base).weight")
            }
            guard let sMeta = lookup("\(base).scales") else {
                throw Qwen4MoEStreamingError.missingTensor("model.\(base).scales")
            }
            guard let bMeta = lookup("\(base).biases") else {
                throw Qwen4MoEStreamingError.missingTensor("model.\(base).biases")
            }
            guard wMeta.dtype == "U32" else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(base).weight must be U32 affine quantized, got \(wMeta.dtype)")
            }
            let (scalesDType, scaleElemBytes) = try floatDType(sMeta.dtype, context: "\(base).scales")
            guard bMeta.dtype == sMeta.dtype else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(base).biases dtype \(bMeta.dtype) != scales dtype \(sMeta.dtype)")
            }
            guard wMeta.shape.count == 3,
                  wMeta.shape[0] == textConfig.numExperts,
                  wMeta.shape[1] == outputDims,
                  sMeta.shape.count == 3,
                  sMeta.shape[0] == textConfig.numExperts,
                  sMeta.shape[1] == outputDims,
                  bMeta.shape == sMeta.shape
            else {
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(base) unexpected shapes weight=\(wMeta.shape) scales=\(sMeta.shape) biases=\(bMeta.shape)")
            }

            let packedCols = wMeta.shape[2]
            let groupCols = sMeta.shape[2]
            let (bits, groupSize) = try inferAffineParams(
                inputDims: inputDims,
                packedCols: packedCols,
                groupCols: groupCols,
                context: base)

            let expectedWRowBytes = UInt64(outputDims * packedCols * 4)
            let expectedSRowBytes = UInt64(outputDims * groupCols * scaleElemBytes)
            guard wMeta.byteLength == expectedWRowBytes * UInt64(textConfig.numExperts),
                  sMeta.byteLength == expectedSRowBytes * UInt64(textConfig.numExperts),
                  bMeta.byteLength == expectedSRowBytes * UInt64(textConfig.numExperts)
            else {
                throw Qwen4MoEStreamingError.invalidSafetensorsHeader(
                    "\(base) byte lengths do not match shapes")
            }

            return Qwen4ProjectionMeta(
                outputDims: outputDims,
                packedCols: packedCols,
                groupCols: groupCols,
                bits: bits,
                groupSize: groupSize,
                scalesDType: scalesDType,
                weight: Qwen4SliceMeta(
                    shardIndex: wMeta.shardIndex,
                    baseFileOffset: wMeta.dataStart + wMeta.byteOffset,
                    perRowBytes: expectedWRowBytes),
                scales: Qwen4SliceMeta(
                    shardIndex: sMeta.shardIndex,
                    baseFileOffset: sMeta.dataStart + sMeta.byteOffset,
                    perRowBytes: expectedSRowBytes),
                biases: Qwen4SliceMeta(
                    shardIndex: bMeta.shardIndex,
                    baseFileOffset: bMeta.dataStart + bMeta.byteOffset,
                    perRowBytes: expectedSRowBytes))
        }

        var expertLayers: [Qwen4LayerExpertsMeta] = []
        expertLayers.reserveCapacity(textConfig.hiddenLayers)
        for layer in 0 ..< textConfig.hiddenLayers {
            let gate = try parseProjection(
                layer: layer,
                name: "gate_proj",
                inputDims: textConfig.hiddenSize,
                outputDims: textConfig.moeIntermediateSize)
            let up = try parseProjection(
                layer: layer,
                name: "up_proj",
                inputDims: textConfig.hiddenSize,
                outputDims: textConfig.moeIntermediateSize)
            let down = try parseProjection(
                layer: layer,
                name: "down_proj",
                inputDims: textConfig.moeIntermediateSize,
                outputDims: textConfig.hiddenSize)
            expertLayers.append(Qwen4LayerExpertsMeta(gate: gate, up: up, down: down))
        }

        let ngramHeads = (textConfig.ngramSize - 1) * textConfig.headsPerNgram
        let headDim = textConfig.pleEmbedDim / ngramHeads
        var pleLayers: [Int: [Qwen4NGramHeadMeta]] = [:]

        for (pleIndex, pleLayerId) in textConfig.pleLayerIds.enumerated() {
            let layer = pleLayerId - 1
            let vocabSizes = Qwen4MoENGramHash.primes(
                from: textConfig.ngramVocabSizeBase,
                skipping: pleIndex * ngramHeads,
                count: ngramHeads)
            var heads: [Qwen4NGramHeadMeta] = []
            heads.reserveCapacity(ngramHeads)

            for head in 0 ..< ngramHeads {
                let vocabSize = vocabSizes[head]
                let base = "layers.\(layer).ple.ple_embedding.ngram_embedding.\(head)"
                guard let wMeta = lookup("\(base).weight") else {
                    throw Qwen4MoEStreamingError.missingTensor("model.\(base).weight")
                }

                if wMeta.dtype == "U32" {
                    guard let sMeta = lookup("\(base).scales") else {
                        throw Qwen4MoEStreamingError.missingTensor("model.\(base).scales")
                    }
                    guard let bMeta = lookup("\(base).biases") else {
                        throw Qwen4MoEStreamingError.missingTensor("model.\(base).biases")
                    }
                    let (scalesDType, scaleElemBytes) = try floatDType(
                        sMeta.dtype, context: "\(base).scales")
                    guard bMeta.dtype == sMeta.dtype else {
                        throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                            "\(base).biases dtype \(bMeta.dtype) != scales dtype \(sMeta.dtype)")
                    }
                    guard wMeta.shape.count == 2,
                          wMeta.shape[0] == vocabSize,
                          sMeta.shape.count == 2,
                          sMeta.shape[0] == vocabSize,
                          bMeta.shape == sMeta.shape
                    else {
                        throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                            "\(base) unexpected quantized embedding shapes weight=\(wMeta.shape) scales=\(sMeta.shape)")
                    }
                    let packedCols = wMeta.shape[1]
                    let groupCols = sMeta.shape[1]
                    let (bits, groupSize) = try inferAffineParams(
                        inputDims: headDim,
                        packedCols: packedCols,
                        groupCols: groupCols,
                        context: base)
                    let wRowBytes = UInt64(packedCols * 4)
                    let sRowBytes = UInt64(groupCols * scaleElemBytes)
                    guard wMeta.byteLength == wRowBytes * UInt64(vocabSize),
                          sMeta.byteLength == sRowBytes * UInt64(vocabSize),
                          bMeta.byteLength == sRowBytes * UInt64(vocabSize)
                    else {
                        throw Qwen4MoEStreamingError.invalidSafetensorsHeader(
                            "\(base) quantized embedding byte lengths mismatch")
                    }
                    heads.append(
                        Qwen4NGramHeadMeta(
                            vocabSize: vocabSize,
                            headDim: headDim,
                            storage: .quantized(
                                packedCols: packedCols,
                                groupCols: groupCols,
                                bits: bits,
                                groupSize: groupSize,
                                scalesDType: scalesDType,
                                weight: Qwen4SliceMeta(
                                    shardIndex: wMeta.shardIndex,
                                    baseFileOffset: wMeta.dataStart + wMeta.byteOffset,
                                    perRowBytes: wRowBytes),
                                scales: Qwen4SliceMeta(
                                    shardIndex: sMeta.shardIndex,
                                    baseFileOffset: sMeta.dataStart + sMeta.byteOffset,
                                    perRowBytes: sRowBytes),
                                biases: Qwen4SliceMeta(
                                    shardIndex: bMeta.shardIndex,
                                    baseFileOffset: bMeta.dataStart + bMeta.byteOffset,
                                    perRowBytes: sRowBytes))))
                } else {
                    let (weightDType, elemBytes) = try floatDType(
                        wMeta.dtype, context: "\(base).weight")
                    guard wMeta.shape == [vocabSize, headDim] else {
                        throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                            "\(base).weight shape \(wMeta.shape) != [\(vocabSize), \(headDim)]")
                    }
                    let wRowBytes = UInt64(headDim * elemBytes)
                    guard wMeta.byteLength == wRowBytes * UInt64(vocabSize) else {
                        throw Qwen4MoEStreamingError.invalidSafetensorsHeader(
                            "\(base).weight byte length mismatch")
                    }
                    heads.append(
                        Qwen4NGramHeadMeta(
                            vocabSize: vocabSize,
                            headDim: headDim,
                            storage: .dense(
                                weightDType: weightDType,
                                weight: Qwen4SliceMeta(
                                    shardIndex: wMeta.shardIndex,
                                    baseFileOffset: wMeta.dataStart + wMeta.byteOffset,
                                    perRowBytes: wRowBytes))))
                }
            }
            pleLayers[layer] = heads
        }

        func tensorDType(_ raw: String, context: String) throws -> DType {
            switch raw {
            case "BF16": return .bfloat16
            case "F16": return .float16
            case "F32": return .float32
            case "I32": return .int32
            case "I64": return .int64
            case "U32": return .uint32
            case "U8": return .uint8
            case "I8": return .int8
            case "I16": return .int16
            case "U16": return .uint16
            case "BOOL": return .bool
            default:
                throw Qwen4MoEStreamingError.unsupportedTensorFormat(
                    "\(context) has unsupported dtype \(raw)")
            }
        }

        var visionTensors: [Qwen4VisionTensorMeta] = []
        var seenVisionKeys = Set<String>()
        for key in tensors.keys.sorted() {
            guard let matchedPrefix = Self.visionPrefixes.first(where: { key.hasPrefix($0) }),
                  !key.contains("position_ids"),
                  let rawMeta = tensors[key]
            else { continue }
            let canonicalKey = String(key.dropFirst(matchedPrefix.count))
            guard !canonicalKey.isEmpty, seenVisionKeys.insert(canonicalKey).inserted else {
                continue
            }
            let dtype = try tensorDType(rawMeta.dtype, context: key)
            visionTensors.append(
                Qwen4VisionTensorMeta(
                    canonicalKey: canonicalKey,
                    shardIndex: rawMeta.shardIndex,
                    fileOffset: rawMeta.dataStart + rawMeta.byteOffset,
                    byteLength: rawMeta.byteLength,
                    dtype: dtype,
                    shape: rawMeta.shape))
        }
        visionTensors.sort {
            if $0.shardIndex != $1.shardIndex { return $0.shardIndex < $1.shardIndex }
            return $0.fileOffset < $1.fileOffset
        }

        return Qwen4SafetensorsIndex(
            shardURLs: shardURLs,
            expertLayers: expertLayers,
            pleLayers: pleLayers,
            visionTensors: visionTensors)
    }
}

// MARK: - Concurrent POSIX pread Shard Reader

private final class Qwen4ShardReader: @unchecked Sendable {
    struct ReadTask {
        let shardIndex: Int
        let fileOffset: UInt64
        let byteCount: Int
        let destination: UnsafeMutableRawPointer
    }

    static var defaultMaxWorkers: Int {
        min(16, max(8, ProcessInfo.processInfo.activeProcessorCount))
    }

    private let condition = NSCondition()
    private var activeReaders = 0
    private var isClosed = false
    private var fds: [Int32]
    private let fileSizes: [UInt64]
    private let shardPaths: [String]
    private let maxWorkers: Int

    init(shardURLs: [URL], maxWorkers: Int = Qwen4ShardReader.defaultMaxWorkers) throws {
        self.maxWorkers = max(1, maxWorkers)
        self.shardPaths = shardURLs.map(\.path)

        var localFds = Array(repeating: Int32(-1), count: shardURLs.count)
        var measuredSizes = Array(repeating: UInt64(0), count: shardURLs.count)
        var cleanupOnThrow = true
        defer {
            if cleanupOnThrow {
                for fd in localFds where fd >= 0 {
                    Darwin.close(fd)
                }
            }
        }

        for (index, url) in shardURLs.enumerated() {
            let fd = open(url.path, O_RDONLY)
            guard fd >= 0 else {
                throw Qwen4MoEStreamingError.ioError(path: url.path, errno: errno)
            }
            localFds[index] = fd
            var st = stat()
            guard fstat(fd, &st) == 0, st.st_size >= 0 else {
                throw Qwen4MoEStreamingError.ioError(path: url.path, errno: errno)
            }
            measuredSizes[index] = UInt64(st.st_size)
            _ = fcntl(fd, F_RDAHEAD, 0)
        }

        self.fds = localFds
        self.fileSizes = measuredSizes
        cleanupOnThrow = false
    }

    deinit {
        close()
    }

    func close() {
        condition.lock()
        guard !isClosed else {
            condition.unlock()
            return
        }
        isClosed = true
        while activeReaders > 0 {
            condition.wait()
        }
        for i in fds.indices where fds[i] >= 0 {
            Darwin.close(fds[i])
            fds[i] = -1
        }
        condition.unlock()
    }

    @discardableResult
    func readSlices(_ tasks: [ReadTask]) throws -> UInt64 {
        guard !tasks.isEmpty else { return 0 }

        let sorted = tasks.sorted {
            if $0.shardIndex != $1.shardIndex { return $0.shardIndex < $1.shardIndex }
            return $0.fileOffset < $1.fileOffset
        }

        condition.lock()
        if isClosed {
            condition.unlock()
            throw Qwen4MoEStreamingError.ioError(path: "closed-reader", errno: EBADF)
        }
        activeReaders += 1
        let activeFds = fds
        condition.unlock()

        defer {
            condition.lock()
            activeReaders -= 1
            if activeReaders == 0 && isClosed {
                condition.broadcast()
            }
            condition.unlock()
        }

        let maxCoalescedBytes = 32 * 1024 * 1024
        var workItems: [ReadTask] = []
        workItems.reserveCapacity(sorted.count)
        var totalBytes: UInt64 = 0

        for task in sorted {
            guard task.shardIndex >= 0, task.shardIndex < activeFds.count else {
                throw Qwen4MoEStreamingError.invalidConfiguration(
                    "Shard index out of bounds: \(task.shardIndex)")
            }
            let fileSize = fileSizes[task.shardIndex]
            let path = shardPaths[task.shardIndex]
            guard task.byteCount >= 0,
                  task.fileOffset <= fileSize,
                  UInt64(task.byteCount) <= fileSize - task.fileOffset
            else {
                throw Qwen4MoEStreamingError.shortRead(
                    "\(path) slice [\(task.fileOffset), +\(task.byteCount)) exceeds file size \(fileSize)")
            }
            guard task.byteCount > 0 else { continue }
            totalBytes += UInt64(task.byteCount)

            if let prev = workItems.last,
               prev.shardIndex == task.shardIndex,
               prev.fileOffset + UInt64(prev.byteCount) == task.fileOffset,
               prev.destination.advanced(by: prev.byteCount) == task.destination,
               prev.byteCount + task.byteCount <= maxCoalescedBytes
            {
                workItems[workItems.count - 1] = ReadTask(
                    shardIndex: prev.shardIndex,
                    fileOffset: prev.fileOffset,
                    byteCount: prev.byteCount + task.byteCount,
                    destination: prev.destination)
            } else {
                workItems.append(task)
            }
        }

        guard !workItems.isEmpty else { return 0 }

        let errorLock = NSLock()
        var firstError: Error?

        func executeItem(_ item: ReadTask) {
            let alreadyFailed = errorLock.withLock { firstError != nil }
            if alreadyFailed { return }
            let fd = activeFds[item.shardIndex]
            let path = shardPaths[item.shardIndex]
            var remaining = item.byteCount
            var offset = item.fileOffset
            var cursor = item.destination

            while remaining > 0 {
                let n = Darwin.pread(fd, cursor, remaining, off_t(offset))
                if n > 0 {
                    remaining -= n
                    offset += UInt64(n)
                    cursor = cursor.advanced(by: n)
                } else if n == 0 {
                    errorLock.withLock {
                        if firstError == nil {
                            firstError = Qwen4MoEStreamingError.shortRead(
                                "\(path) EOF at offset \(offset) with \(remaining) bytes remaining")
                        }
                    }
                    return
                } else {
                    let code = errno
                    if code == EINTR { continue }
                    errorLock.withLock {
                        if firstError == nil {
                            firstError = Qwen4MoEStreamingError.ioError(path: path, errno: code)
                        }
                    }
                    return
                }
            }
        }

        if workItems.count == 1 || maxWorkers == 1 {
            for item in workItems {
                executeItem(item)
                if firstError != nil { break }
            }
        } else {
            let workerCount = min(maxWorkers, workItems.count)
            let chunkSize = (workItems.count + workerCount - 1) / workerCount
            DispatchQueue.concurrentPerform(iterations: workerCount) { worker in
                let start = worker * chunkSize
                let end = min(start + chunkSize, workItems.count)
                guard start < end else { return }
                for idx in start ..< end {
                    executeItem(workItems[idx])
                }
            }
        }

        if let firstError {
            throw firstError
        }
        return totalBytes
    }
}

// MARK: - Slot Buffers

private final class Qwen4ProjectionSlotBuffers {
    let weight: MLXArray
    let scales: MLXArray
    let biases: MLXArray
    let weightPtr: UnsafeMutableRawPointer
    let scalesPtr: UnsafeMutableRawPointer
    let biasesPtr: UnsafeMutableRawPointer

    init(slotCount: Int, meta: Qwen4ProjectionMeta) throws {
        let w = MLXArray.zeros([slotCount, meta.outputDims, meta.packedCols], dtype: .uint32)
        let s = MLXArray.zeros([slotCount, meta.outputDims, meta.groupCols], dtype: meta.scalesDType)
        let b = MLXArray.zeros([slotCount, meta.outputDims, meta.groupCols], dtype: meta.scalesDType)
        eval(w, s, b)
        self.weight = w
        self.scales = s
        self.biases = b
        self.weightPtr = try Self.writableBasePointer(w)
        self.scalesPtr = try Self.writableBasePointer(s)
        self.biasesPtr = try Self.writableBasePointer(b)
    }

    static func writableBasePointer(_ array: MLXArray) throws -> UnsafeMutableRawPointer {
        let view = array.asData(access: .noCopy)
        guard view.data.count >= array.nbytes, array.nbytes > 16 else {
            throw Qwen4MoEStreamingError.zeroCopyAliasingFailed
        }
        return try view.data.withUnsafeBytes { rawBuf in
            guard let base = rawBuf.baseAddress else {
                throw Qwen4MoEStreamingError.zeroCopyAliasingFailed
            }
            return UnsafeMutableRawPointer(mutating: base)
        }
    }

    func appendReadTasks(
        forExpert expert: Int,
        intoSlot slot: Int,
        meta: Qwen4ProjectionMeta,
        tasks: inout [Qwen4ShardReader.ReadTask]
    ) {
        let wBytes = meta.weight.perRowBytes
        tasks.append(
            Qwen4ShardReader.ReadTask(
                shardIndex: meta.weight.shardIndex,
                fileOffset: meta.weight.baseFileOffset + UInt64(expert) * wBytes,
                byteCount: Int(wBytes),
                destination: weightPtr.advanced(by: slot * Int(wBytes))))

        let sBytes = meta.scales.perRowBytes
        tasks.append(
            Qwen4ShardReader.ReadTask(
                shardIndex: meta.scales.shardIndex,
                fileOffset: meta.scales.baseFileOffset + UInt64(expert) * sBytes,
                byteCount: Int(sBytes),
                destination: scalesPtr.advanced(by: slot * Int(sBytes))))

        let bBytes = meta.biases.perRowBytes
        tasks.append(
            Qwen4ShardReader.ReadTask(
                shardIndex: meta.biases.shardIndex,
                fileOffset: meta.biases.baseFileOffset + UInt64(expert) * bBytes,
                byteCount: Int(bBytes),
                destination: biasesPtr.advanced(by: slot * Int(bBytes))))
    }

    func copySlot(
        from src: Qwen4ProjectionSlotBuffers,
        srcSlot: Int,
        into dstSlot: Int,
        meta: Qwen4ProjectionMeta
    ) {
        let wBytes = Int(meta.weight.perRowBytes)
        let sBytes = Int(meta.scales.perRowBytes)
        let bBytes = Int(meta.biases.perRowBytes)
        memcpy(
            weightPtr.advanced(by: dstSlot * wBytes),
            src.weightPtr.advanced(by: srcSlot * wBytes),
            wBytes)
        memcpy(
            scalesPtr.advanced(by: dstSlot * sBytes),
            src.scalesPtr.advanced(by: srcSlot * sBytes),
            sBytes)
        memcpy(
            biasesPtr.advanced(by: dstSlot * bBytes),
            src.biasesPtr.advanced(by: srcSlot * bBytes),
            bBytes)
    }
}

private final class Qwen4LayerSlotBuffers {
    let gate: Qwen4ProjectionSlotBuffers
    let up: Qwen4ProjectionSlotBuffers
    let down: Qwen4ProjectionSlotBuffers

    init(slotCount: Int, meta: Qwen4LayerExpertsMeta) throws {
        self.gate = try Qwen4ProjectionSlotBuffers(slotCount: slotCount, meta: meta.gate)
        self.up = try Qwen4ProjectionSlotBuffers(slotCount: slotCount, meta: meta.up)
        self.down = try Qwen4ProjectionSlotBuffers(slotCount: slotCount, meta: meta.down)
    }

    func appendReadTasks(
        forExpert expert: Int,
        intoSlot slot: Int,
        meta: Qwen4LayerExpertsMeta,
        tasks: inout [Qwen4ShardReader.ReadTask]
    ) {
        gate.appendReadTasks(forExpert: expert, intoSlot: slot, meta: meta.gate, tasks: &tasks)
        up.appendReadTasks(forExpert: expert, intoSlot: slot, meta: meta.up, tasks: &tasks)
        down.appendReadTasks(forExpert: expert, intoSlot: slot, meta: meta.down, tasks: &tasks)
    }

    func copySlot(
        from src: Qwen4LayerSlotBuffers,
        srcSlot: Int,
        into dstSlot: Int,
        meta: Qwen4LayerExpertsMeta
    ) {
        gate.copySlot(from: src.gate, srcSlot: srcSlot, into: dstSlot, meta: meta.gate)
        up.copySlot(from: src.up, srcSlot: srcSlot, into: dstSlot, meta: meta.up)
        down.copySlot(from: src.down, srcSlot: srcSlot, into: dstSlot, meta: meta.down)
    }

    func verifyZeroCopyAliasing() throws {
        let sentinel: UInt32 = 0xA55A_5AA5
        gate.weightPtr.storeBytes(of: sentinel, as: UInt32.self)
        let observed = gate.weight[0, 0, 0].item(UInt32.self)
        gate.weightPtr.storeBytes(of: UInt32(0), as: UInt32.self)
        let restored = gate.weight[0, 0, 0].item(UInt32.self)
        guard observed == sentinel, restored == 0 else {
            throw Qwen4MoEStreamingError.zeroCopyAliasingFailed
        }
    }
}

private struct Qwen4ProjectionStagingGeometry: Equatable, Sendable {
    let outputDims: Int
    let packedCols: Int
    let groupCols: Int
    let bits: Int
    let groupSize: Int
    let scalesDType: DType

    init(_ meta: Qwen4ProjectionMeta) {
        self.outputDims = meta.outputDims
        self.packedCols = meta.packedCols
        self.groupCols = meta.groupCols
        self.bits = meta.bits
        self.groupSize = meta.groupSize
        self.scalesDType = meta.scalesDType
    }
}

private struct Qwen4LayerStagingGeometry: Equatable, Sendable {
    let gate: Qwen4ProjectionStagingGeometry
    let up: Qwen4ProjectionStagingGeometry
    let down: Qwen4ProjectionStagingGeometry

    init(_ meta: Qwen4LayerExpertsMeta) {
        self.gate = Qwen4ProjectionStagingGeometry(meta.gate)
        self.up = Qwen4ProjectionStagingGeometry(meta.up)
        self.down = Qwen4ProjectionStagingGeometry(meta.down)
    }
}

// MARK: - Per-Layer Bounded Decaying-LFU Expert Cache

private final class Qwen4LayerExpertCache: @unchecked Sendable {
    let layer: Int
    let numExperts: Int
    let topK: Int
    let slotCapacity: Int
    let isIdentityFullCache: Bool
    let residentBytes: UInt64

    private let isFinalLayer: Bool
    private let meta: Qwen4LayerExpertsMeta
    private let reader: Qwen4ShardReader
    private let buffers: Qwen4LayerSlotBuffers
    private weak var owner: Qwen4MoEStreamer?

    private let lock = NSLock()
    private let forwardSerialLock = NSLock()
    private var closed = false
    private var allExpertsResident = false
    private var tickCounter: UInt64 = 0
    private var slotToExpert: [Int]
    private var expertToSlot: [Int]
    private var lastUsedTick: [UInt64]
    private var expertUseCount: [UInt32]
    private var totalUseSteps: UInt64 = 0
    private var lastReader: MLXArray?
    private var lastReaderEpoch: UInt64 = 0
    private var slotLastReaderEpoch: [UInt64]
    private var slotLastReader: [MLXArray?]

    // Zero-alloc hot-path scratch buffers (owned by forwardSerialLock).
    private var seenEpoch: UInt64 = 0
    private var expertSeenEpoch: [UInt64]
    private var pinEpoch: UInt64 = 0
    private var slotPinnedEpoch: [UInt64]
    private var expertSlotMap: [Int]
    private var uniqueExpertsScratch: [Int]
    private var missExpertsScratch: [Int]
    private var missesScratch: [(expert: Int, slot: Int)]
    private var slotIDsScratch: [UInt32]
    private var readTasksScratch: [Qwen4ShardReader.ReadTask]
    private var usedSlotsScratch: [Int]

    init(
        layer: Int,
        isFinalLayer: Bool,
        numExperts: Int,
        topK: Int,
        slotCapacity: Int,
        meta: Qwen4LayerExpertsMeta,
        reader: Qwen4ShardReader,
        owner: Qwen4MoEStreamer
    ) throws {
        let effectiveSlots = max(topK, min(slotCapacity, numExperts))
        self.layer = layer
        self.isFinalLayer = isFinalLayer
        self.numExperts = numExperts
        self.topK = topK
        self.slotCapacity = effectiveSlots
        self.isIdentityFullCache = (effectiveSlots == numExperts)
        self.meta = meta
        self.reader = reader
        self.owner = owner
        self.buffers = try Qwen4LayerSlotBuffers(slotCount: effectiveSlots, meta: meta)
        self.slotToExpert = Array(repeating: -1, count: effectiveSlots)
        self.expertToSlot = Array(repeating: -1, count: numExperts)
        self.lastUsedTick = Array(repeating: 0, count: effectiveSlots)
        self.expertUseCount = Array(repeating: 0, count: numExperts)
        self.slotLastReaderEpoch = Array(repeating: 0, count: effectiveSlots)
        self.slotLastReader = Array(repeating: nil, count: isFinalLayer ? effectiveSlots : 0)
        self.expertSeenEpoch = Array(repeating: 0, count: numExperts)
        self.slotPinnedEpoch = Array(repeating: 0, count: effectiveSlots)
        self.expertSlotMap = Array(repeating: -1, count: numExperts)
        self.uniqueExpertsScratch = []
        self.uniqueExpertsScratch.reserveCapacity(numExperts)
        self.missExpertsScratch = []
        self.missExpertsScratch.reserveCapacity(effectiveSlots)
        self.missesScratch = []
        self.missesScratch.reserveCapacity(effectiveSlots)
        self.slotIDsScratch = []
        self.slotIDsScratch.reserveCapacity(max(topK * 4, 64))
        self.readTasksScratch = []
        self.readTasksScratch.reserveCapacity(effectiveSlots * 9)
        self.usedSlotsScratch = []
        self.usedSlotsScratch.reserveCapacity(effectiveSlots)
        self.residentBytes = UInt64(effectiveSlots) * meta.perExpertTotalBytes
    }

    func verifyZeroCopyAliasing() throws {
        try lock.withLock {
            try buffers.verifyZeroCopyAliasing()
        }
    }

    /// When configured as a full identity cache (`slotCapacity == numExperts`), eagerly
    /// loads all experts in coalesced contiguous slices once at init so forward enters
    /// the zero-sync GPU fast path immediately.
    func preloadAllExpertsIfIdentity() throws {
        guard isIdentityFullCache else { return }
        var tasks: [Qwen4ShardReader.ReadTask] = []
        tasks.reserveCapacity(numExperts * 9)
        for expert in 0 ..< numExperts {
            buffers.appendReadTasks(forExpert: expert, intoSlot: expert, meta: meta, tasks: &tasks)
        }
        _ = try reader.readSlices(tasks)
        lock.withLock {
            guard !closed else { return }
            for expert in 0 ..< numExperts {
                tickCounter &+= 1
                slotToExpert[expert] = expert
                expertToSlot[expert] = expert
                lastUsedTick[expert] = tickCounter
            }
            allExpertsResident = true
        }
    }

    func close() {
        let readersToSync: [MLXArray] = lock.withLock {
            closed = true
            allExpertsResident = false
            var pending: [MLXArray] = []
            if let r = lastReader {
                pending.append(r)
                lastReader = nil
            }
            if isFinalLayer {
                for i in slotLastReader.indices {
                    if let r = slotLastReader[i] {
                        pending.append(r)
                        slotLastReader[i] = nil
                    }
                }
            }
            for i in slotToExpert.indices {
                slotToExpert[i] = -1
                lastUsedTick[i] = 0
                slotLastReaderEpoch[i] = 0
            }
            for i in expertToSlot.indices {
                expertToSlot[i] = -1
                expertUseCount[i] = 0
            }
            totalUseSteps = 0
            lastReaderEpoch = 0
            return pending
        }
        if !readersToSync.isEmpty {
            eval(readersToSync)
        }
    }

    func forward(
        _ x: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        onBeforeIO: (() -> Void)? = nil
    ) throws -> MLXArray {
        // Zero-sync full identity cache fast path (slot e == expert e):
        // skip eval(indices), CPU readback, and priorReader barriers completely.
        let useIdentityFastPath: Bool = try lock.withLock {
            guard !closed else {
                throw Qwen4MoEStreamingError.ioError(path: "closed-layer-cache", errno: EBADF)
            }
            return allExpertsResident
        }
        if useIdentityFastPath {
            let indicesU32 = indices.dtype == .uint32 ? indices : indices.asType(.uint32)
            let totalPairs = indicesU32.size
            guard totalPairs > 0 else {
                return MLXArray.zeros(like: x)
            }
            owner?.recordExpertStats(
                requests: totalPairs,
                hits: totalPairs,
                misses: 0,
                bytesRead: 0,
                ioNanoseconds: 0,
                priorReaderSyncs: 0)
            let routed = Self.computeSwitchGLU(
                x: x,
                slotIndices: indicesU32,
                weights: weights,
                gate: (buffers.gate.weight, buffers.gate.scales, buffers.gate.biases, meta.gate),
                up: (buffers.up.weight, buffers.up.scales, buffers.up.biases, meta.up),
                down: (buffers.down.weight, buffers.down.scales, buffers.down.biases, meta.down))
            lock.withLock {
                guard !closed else { return }
                lastReader = routed
            }
            return routed
        }

        forwardSerialLock.lock()
        defer { forwardSerialLock.unlock() }

        let indicesU32 = indices.dtype == .uint32 ? indices : indices.asType(.uint32)
        let shape = x.shape
        let b = shape[0]
        let l = shape[1]
        let d = shape[2]
        let k = indicesU32.dim(-1)
        let totalPairs = b * l * k
        guard totalPairs > 0 else {
            return MLXArray.zeros(like: x)
        }

        eval(x, indicesU32)
        let rawIndices = indicesU32.asData(access: .noCopyIfContiguous)
        if rawIndices.data.count >= totalPairs * MemoryLayout<UInt32>.stride {
            return try rawIndices.data.withUnsafeBytes { rawBuf in
                let typed = rawBuf.bindMemory(to: UInt32.self)
                let slice = UnsafeBufferPointer(rebasing: typed.prefix(totalPairs))
                return try forwardWithIndicesBuffer(
                    x,
                    indicesShape: indicesU32.shape,
                    flatIndices: slice,
                    weights: weights,
                    b: b,
                    l: l,
                    k: k,
                    d: d,
                    onBeforeIO: onBeforeIO)
            }
        } else {
            let fallback = indicesU32.asArray(UInt32.self)
            guard fallback.count == totalPairs else {
                throw Qwen4MoEStreamingError.invalidConfiguration(
                    "Router indices count mismatch at layer \(layer): \(fallback.count) != \(totalPairs)")
            }
            return try fallback.withUnsafeBufferPointer { slice in
                try forwardWithIndicesBuffer(
                    x,
                    indicesShape: indicesU32.shape,
                    flatIndices: slice,
                    weights: weights,
                    b: b,
                    l: l,
                    k: k,
                    d: d,
                    onBeforeIO: onBeforeIO)
            }
        }
    }

    private func forwardWithIndicesBuffer(
        _ x: MLXArray,
        indicesShape: [Int],
        flatIndices: UnsafeBufferPointer<UInt32>,
        weights: MLXArray,
        b: Int,
        l: Int,
        k: Int,
        d: Int,
        onBeforeIO: (() -> Void)?
    ) throws -> MLXArray {
        // Collect unique active experts and validate bounds with zero heap allocations.
        seenEpoch &+= 1
        if seenEpoch == 0 {
            for i in expertSeenEpoch.indices { expertSeenEpoch[i] = 0 }
            seenEpoch = 1
        }
        let currentSeenEpoch = seenEpoch
        uniqueExpertsScratch.removeAll(keepingCapacity: true)

        for raw in flatIndices {
            let e = Int(raw)
            guard e >= 0, e < numExperts else {
                throw Qwen4MoEStreamingError.invalidConfiguration(
                    "Invalid expert ID \(e) at layer \(layer) (numExperts=\(numExperts))")
            }
            if expertSeenEpoch[e] != currentSeenEpoch {
                expertSeenEpoch[e] = currentSeenEpoch
                uniqueExpertsScratch.append(e)
            }
        }

        if uniqueExpertsScratch.count <= slotCapacity {
            return try forwardResidentSlots(
                x,
                indicesShape: indicesShape,
                flatIndices: flatIndices,
                weights: weights,
                onBeforeIO: onBeforeIO)
        } else {
            return try forwardStagedPrefill(
                x,
                flatIndices: Array(flatIndices),
                weights: weights,
                b: b,
                l: l,
                k: k,
                d: d,
                onBeforeIO: onBeforeIO)
        }
    }

    // MARK: - Fast Path A (All active experts fit in persistent decaying-LFU slots)

    private func forwardResidentSlots(
        _ x: MLXArray,
        indicesShape: [Int],
        flatIndices: UnsafeBufferPointer<UInt32>,
        weights: MLXArray,
        onBeforeIO: (() -> Void)?
    ) throws -> MLXArray {
        // Phase 1: determine hits vs misses under lock, pinning requested experts.
        missExpertsScratch.removeAll(keepingCapacity: true)
        missesScratch.removeAll(keepingCapacity: true)
        usedSlotsScratch.removeAll(keepingCapacity: true)
        var priorReaderToSync: MLXArray?
        var olderReadersToSync: [MLXArray] = []

        try lock.withLock {
            guard !closed else {
                throw Qwen4MoEStreamingError.ioError(path: "closed-layer-cache", errno: EBADF)
            }

            totalUseSteps &+= 1
            if (totalUseSteps & 2047) == 0 {
                for i in expertUseCount.indices {
                    expertUseCount[i] >>= 1
                }
            }

            pinEpoch &+= 1
            if pinEpoch == 0 {
                for i in slotPinnedEpoch.indices { slotPinnedEpoch[i] = 0 }
                pinEpoch = 1
            }
            let currentPinEpoch = pinEpoch

            // First pin hits so misses never evict an expert needed in the same call.
            for e in uniqueExpertsScratch {
                expertUseCount[e] &+= 1
                let s = expertToSlot[e]
                if s >= 0 {
                    tickCounter &+= 1
                    lastUsedTick[s] = tickCounter
                    slotPinnedEpoch[s] = currentPinEpoch
                    expertSlotMap[e] = s
                    usedSlotsScratch.append(s)
                } else {
                    missExpertsScratch.append(e)
                }
            }

            if !missExpertsScratch.isEmpty {
                var needsLastReaderSync = false
                for e in missExpertsScratch {
                    let victim = pickVictimSlotLocked(pinEpoch: currentPinEpoch)
                    if lastReader != nil && slotLastReaderEpoch[victim] == lastReaderEpoch {
                        needsLastReaderSync = true
                    } else if isFinalLayer, let older = slotLastReader[victim] {
                        olderReadersToSync.append(older)
                        slotLastReader[victim] = nil
                    }
                    let evicted = slotToExpert[victim]
                    if evicted >= 0 {
                        expertToSlot[evicted] = -1
                    }
                    slotToExpert[victim] = -1
                    slotLastReaderEpoch[victim] = 0
                    slotPinnedEpoch[victim] = currentPinEpoch
                    missesScratch.append((expert: e, slot: victim))
                    expertSlotMap[e] = victim
                    usedSlotsScratch.append(victim)
                }

                if needsLastReaderSync {
                    priorReaderToSync = lastReader
                    lastReader = nil
                    if isFinalLayer {
                        for i in slotLastReader.indices where slotLastReaderEpoch[i] == lastReaderEpoch {
                            slotLastReader[i] = nil
                        }
                    }
                }
            }
        }

        // Phase 2: drain prior GPU reader ONLY when an evicted slot overlaps lastReader, then pread misses.
        if let priorReaderToSync {
            eval(priorReaderToSync)
        }
        if !olderReadersToSync.isEmpty {
            eval(olderReadersToSync)
        }

        var bytesRead: UInt64 = 0
        var ioNs: UInt64 = 0
        if !missesScratch.isEmpty {
            readTasksScratch.removeAll(keepingCapacity: true)
            for item in missesScratch {
                buffers.appendReadTasks(
                    forExpert: item.expert,
                    intoSlot: item.slot,
                    meta: meta,
                    tasks: &readTasksScratch)
            }
            onBeforeIO?()
            let t0 = DispatchTime.now().uptimeNanoseconds
            bytesRead = try reader.readSlices(readTasksScratch)
            let t1 = DispatchTime.now().uptimeNanoseconds
            ioNs = t1 &- t0

            // Commit loaded slots (fail-closed if closed concurrently).
            try lock.withLock {
                guard !closed else {
                    throw Qwen4MoEStreamingError.ioError(path: "closed-layer-cache", errno: EBADF)
                }
                for item in missesScratch {
                    tickCounter &+= 1
                    slotToExpert[item.slot] = item.expert
                    expertToSlot[item.expert] = item.slot
                    lastUsedTick[item.slot] = tickCounter
                }
            }
        }

        slotIDsScratch.removeAll(keepingCapacity: true)
        for i in 0 ..< flatIndices.count {
            slotIDsScratch.append(UInt32(expertSlotMap[Int(flatIndices[i])]))
        }
        let slotIndices = slotIDsScratch.withUnsafeBufferPointer { ptr in
            MLXArray(ptr, indicesShape)
        }

        let routed = Self.computeSwitchGLU(
            x: x,
            slotIndices: slotIndices,
            weights: weights,
            gate: (buffers.gate.weight, buffers.gate.scales, buffers.gate.biases, meta.gate),
            up: (buffers.up.weight, buffers.up.scales, buffers.up.biases, meta.up),
            down: (buffers.down.weight, buffers.down.scales, buffers.down.biases, meta.down))

        lock.withLock {
            guard !closed else { return }
            lastReaderEpoch &+= 1
            if lastReaderEpoch == 0 {
                for i in slotLastReaderEpoch.indices { slotLastReaderEpoch[i] = 0 }
                lastReaderEpoch = 1
            }
            let currentEpoch = lastReaderEpoch
            lastReader = routed
            for slot in usedSlotsScratch {
                slotLastReaderEpoch[slot] = currentEpoch
                if isFinalLayer {
                    slotLastReader[slot] = routed
                }
            }
        }

        let totalReqs = flatIndices.count
        let missCount = missesScratch.count
        owner?.recordExpertStats(
            requests: totalReqs,
            hits: max(0, totalReqs - missCount),
            misses: missCount,
            bytesRead: bytesRead,
            ioNanoseconds: ioNs,
            priorReaderSyncs: priorReaderToSync != nil ? 1 : 0)
        return routed
    }

    // MARK: - Fast Path B (Large prefill activating > slotCapacity unique experts)

    private func forwardStagedPrefill(
        _ x: MLXArray,
        flatIndices: [UInt32],
        weights: MLXArray,
        b: Int,
        l: Int,
        k: Int,
        d: Int,
        onBeforeIO: (() -> Void)?
    ) throws -> MLXArray {
        let rowsCount = b * l
        let totalPairs = rowsCount * k

        // O(totalPairs) flat CSR histogram grouped by expert ID.
        var expertCounts = [Int](repeating: 0, count: numExperts)
        var lastRowExperts: [Int] = []
        lastRowExperts.reserveCapacity(k)
        let lastRowStart = (rowsCount - 1) * k
        for p in 0 ..< totalPairs {
            let e = Int(flatIndices[p])
            expertCounts[e] += 1
            if p >= lastRowStart, !lastRowExperts.contains(e) {
                lastRowExperts.append(e)
            }
        }

        var activeExperts: [Int] = []
        activeExperts.reserveCapacity(numExperts)
        var expertOffsets = [Int](repeating: 0, count: numExperts + 1)
        var running = 0
        for e in 0 ..< numExperts {
            expertOffsets[e] = running
            let c = expertCounts[e]
            if c > 0 {
                activeExperts.append(e)
                running += c
            }
        }
        expertOffsets[numExperts] = running

        var pairRows = [Int32](repeating: 0, count: totalPairs)
        var pairIDs = [Int32](repeating: 0, count: totalPairs)
        var cursor = expertOffsets
        for p in 0 ..< totalPairs {
            let e = Int(flatIndices[p])
            let dst = cursor[e]
            cursor[e] = dst + 1
            pairRows[dst] = Int32(p / k)
            pairIDs[dst] = Int32(p)
        }

        // Partition activeExperts into resident hits and SSD misses under lock (no unconditional drain).
        var residentSlotOf = [Int](repeating: -1, count: numExperts)
        var residentExperts: [Int] = []
        residentExperts.reserveCapacity(min(activeExperts.count, slotCapacity))
        var missingExperts: [Int] = []
        missingExperts.reserveCapacity(activeExperts.count)
        var usedResidentSlots: [Int] = []
        usedResidentSlots.reserveCapacity(min(activeExperts.count, slotCapacity))

        try lock.withLock {
            guard !closed else {
                throw Qwen4MoEStreamingError.ioError(path: "closed-layer-cache", errno: EBADF)
            }
            totalUseSteps &+= 1
            if (totalUseSteps & 2047) == 0 {
                for i in expertUseCount.indices {
                    expertUseCount[i] >>= 1
                }
            }
            for e in activeExperts {
                expertUseCount[e] &+= UInt32(expertCounts[e])
                let s = expertToSlot[e]
                if s >= 0 {
                    tickCounter &+= 1
                    lastUsedTick[s] = tickCounter
                    residentSlotOf[e] = s
                    residentExperts.append(e)
                    usedResidentSlots.append(s)
                } else {
                    missingExperts.append(e)
                }
            }
        }

        let xFlat = x.reshaped(rowsCount, d)
        var partOutputs: [MLXArray] = []
        partOutputs.reserveCapacity(4)
        var outputPairIDs: [Int32] = []
        outputPairIDs.reserveCapacity(totalPairs)

        // Pass 1: Resident hits directly against persistent slot buffers (zero copies, zero SSD reads).
        if !residentExperts.isEmpty {
            residentExperts.sort { residentSlotOf[$0] < residentSlotOf[$1] }
            var residentRowIDs: [Int32] = []
            var residentSlotIDs: [UInt32] = []
            residentRowIDs.reserveCapacity(totalPairs)
            residentSlotIDs.reserveCapacity(totalPairs)

            for e in residentExperts {
                let slot = UInt32(residentSlotOf[e])
                let lo = expertOffsets[e]
                let hi = expertOffsets[e + 1]
                for idx in lo ..< hi {
                    residentRowIDs.append(pairRows[idx])
                    residentSlotIDs.append(slot)
                    outputPairIDs.append(pairIDs[idx])
                }
            }

            let xGathered = xFlat[MLXArray(residentRowIDs)].expandedDimensions(axis: 1)
            let rhs = MLXArray(residentSlotIDs)
            let xGate = gatherQuantizedMM(
                xGathered, buffers.gate.weight, scales: buffers.gate.scales, biases: buffers.gate.biases,
                rhsIndices: rhs, transpose: true,
                groupSize: meta.gate.groupSize, bits: meta.gate.bits,
                mode: .affine, sortedIndices: true)
            let xUp = gatherQuantizedMM(
                xGathered, buffers.up.weight, scales: buffers.up.scales, biases: buffers.up.biases,
                rhsIndices: rhs, transpose: true,
                groupSize: meta.up.groupSize, bits: meta.up.bits,
                mode: .affine, sortedIndices: true)
            let activated = qwen4SwiGLU(xGate, xUp)
            let downOut = gatherQuantizedMM(
                activated, buffers.down.weight, scales: buffers.down.scales, biases: buffers.down.biases,
                rhsIndices: rhs, transpose: true,
                groupSize: meta.down.groupSize, bits: meta.down.bits,
                mode: .affine, sortedIndices: true)
                .squeezed(axis: 1)
            partOutputs.append(downOut)
        }

        // Pass 2: Missing experts streamed zero-copy into the shared streamer staging buffer.
        var totalMissExperts = 0
        var totalBytesRead: UInt64 = 0
        var totalIoNs: UInt64 = 0
        var stagedPriorSyncs = 0

        if !missingExperts.isEmpty {
            guard let owner else {
                throw Qwen4MoEStreamingError.ioError(path: "closed-streamer", errno: EBADF)
            }
            let (staging, stageCap) = try owner.acquireStagingBuffer(
                for: meta, slotCapacity: slotCapacity)

            // Smart warm-seed plan: never evict any slot in usedResidentSlots (Pass 1 reads them lazily).
            let maxSeedCount = max(0, slotCapacity - residentExperts.count)
            var warmSeedTargets = Set<Int>()
            if maxSeedCount > 0 {
                warmSeedTargets.reserveCapacity(maxSeedCount)
                for e in lastRowExperts where residentSlotOf[e] < 0 {
                    warmSeedTargets.insert(e)
                    if warmSeedTargets.count == maxSeedCount { break }
                }
                if warmSeedTargets.count < maxSeedCount {
                    let remainingCandidates = missingExperts
                        .filter { !warmSeedTargets.contains($0) }
                        .sorted { lhs, rhs in
                            let lc = expertCounts[lhs]
                            let rc = expertCounts[rhs]
                            if lc != rc { return lc > rc }
                            return lhs < rhs
                        }
                    for e in remainingCandidates {
                        warmSeedTargets.insert(e)
                        if warmSeedTargets.count == maxSeedCount { break }
                    }
                }
            }

            var seededSlots: [Int] = []
            seededSlots.reserveCapacity(maxSeedCount)
            var invokedBeforeIO = false
            var readTasks: [Qwen4ShardReader.ReadTask] = []
            readTasks.reserveCapacity(stageCap * 9)

            var start = 0
            while start < missingExperts.count {
                let end = min(start + stageCap, missingExperts.count)
                let chunkExperts = missingExperts[start ..< end]

                readTasks.removeAll(keepingCapacity: true)
                for (localIdx, e) in chunkExperts.enumerated() {
                    staging.appendReadTasks(forExpert: e, intoSlot: localIdx, meta: meta, tasks: &readTasks)
                }

                if !invokedBeforeIO {
                    invokedBeforeIO = true
                    onBeforeIO?()
                }
                let t0 = DispatchTime.now().uptimeNanoseconds
                totalBytesRead &+= try reader.readSlices(readTasks)
                let t1 = DispatchTime.now().uptimeNanoseconds
                totalIoNs &+= (t1 &- t0)
                totalMissExperts += chunkExperts.count

                // Warm-seed planned targets from this chunk into non-resident persistent slots.
                if !warmSeedTargets.isEmpty {
                    var chunkSeedTargets: [(localIdx: Int, expert: Int)] = []
                    for (localIdx, e) in chunkExperts.enumerated() where warmSeedTargets.contains(e) {
                        chunkSeedTargets.append((localIdx: localIdx, expert: e))
                    }
                    if !chunkSeedTargets.isEmpty {
                        var plannedCopies: [(srcSlot: Int, dstSlot: Int, expert: Int)] = []
                        plannedCopies.reserveCapacity(chunkSeedTargets.count)
                        var priorReaderToSync: MLXArray?
                        var olderReadersToSync: [MLXArray] = []

                        try lock.withLock {
                            guard !closed else {
                                throw Qwen4MoEStreamingError.ioError(
                                    path: "closed-layer-cache", errno: EBADF)
                            }
                            pinEpoch &+= 1
                            if pinEpoch == 0 {
                                for i in slotPinnedEpoch.indices { slotPinnedEpoch[i] = 0 }
                                pinEpoch = 1
                            }
                            let currentPinEpoch = pinEpoch
                            for s in usedResidentSlots {
                                slotPinnedEpoch[s] = currentPinEpoch
                            }
                            for s in seededSlots {
                                slotPinnedEpoch[s] = currentPinEpoch
                            }

                            var needsLastReaderSync = false
                            for target in chunkSeedTargets {
                                guard expertToSlot[target.expert] < 0 else { continue }
                                guard let victim = pickVictimSlotIfAvailableLocked(
                                    pinEpoch: currentPinEpoch,
                                    allowLastReaderFallback: false)
                                else {
                                    break
                                }
                                if lastReader != nil && slotLastReaderEpoch[victim] == lastReaderEpoch {
                                    needsLastReaderSync = true
                                } else if isFinalLayer, let older = slotLastReader[victim] {
                                    olderReadersToSync.append(older)
                                    slotLastReader[victim] = nil
                                }
                                let evicted = slotToExpert[victim]
                                if evicted >= 0 {
                                    expertToSlot[evicted] = -1
                                }
                                slotToExpert[victim] = -1
                                slotLastReaderEpoch[victim] = 0
                                slotPinnedEpoch[victim] = currentPinEpoch
                                plannedCopies.append(
                                    (srcSlot: target.localIdx, dstSlot: victim, expert: target.expert))
                            }

                            if needsLastReaderSync {
                                priorReaderToSync = lastReader
                                lastReader = nil
                                if isFinalLayer {
                                    for i in slotLastReader.indices
                                        where slotLastReaderEpoch[i] == lastReaderEpoch
                                    {
                                        slotLastReader[i] = nil
                                    }
                                }
                            }
                        }

                        if priorReaderToSync != nil || !olderReadersToSync.isEmpty {
                            if let priorReaderToSync {
                                olderReadersToSync.append(priorReaderToSync)
                            }
                            eval(olderReadersToSync)
                            stagedPriorSyncs += 1
                        }

                        if !plannedCopies.isEmpty {
                            for copy in plannedCopies {
                                buffers.copySlot(
                                    from: staging,
                                    srcSlot: copy.srcSlot,
                                    into: copy.dstSlot,
                                    meta: meta)
                            }
                            try lock.withLock {
                                guard !closed else {
                                    throw Qwen4MoEStreamingError.ioError(
                                        path: "closed-layer-cache", errno: EBADF)
                                }
                                for copy in plannedCopies {
                                    tickCounter &+= 1
                                    slotToExpert[copy.dstSlot] = copy.expert
                                    expertToSlot[copy.expert] = copy.dstSlot
                                    lastUsedTick[copy.dstSlot] = tickCounter
                                    slotLastReaderEpoch[copy.dstSlot] = 0
                                    seededSlots.append(copy.dstSlot)
                                }
                            }
                        }
                    }
                }

                // Build sorted (row, localSlot) assignments for this chunk.
                var chunkRowIDs: [Int32] = []
                var chunkSlotIDs: [UInt32] = []
                for (localIdx, e) in chunkExperts.enumerated() {
                    let lo = expertOffsets[e]
                    let hi = expertOffsets[e + 1]
                    for idx in lo ..< hi {
                        chunkRowIDs.append(pairRows[idx])
                        chunkSlotIDs.append(UInt32(localIdx))
                        outputPairIDs.append(pairIDs[idx])
                    }
                }

                let xGathered = xFlat[MLXArray(chunkRowIDs)].expandedDimensions(axis: 1)
                let rhs = MLXArray(chunkSlotIDs)
                let xGate = gatherQuantizedMM(
                    xGathered, staging.gate.weight, scales: staging.gate.scales, biases: staging.gate.biases,
                    rhsIndices: rhs, transpose: true,
                    groupSize: meta.gate.groupSize, bits: meta.gate.bits,
                    mode: .affine, sortedIndices: true)
                let xUp = gatherQuantizedMM(
                    xGathered, staging.up.weight, scales: staging.up.scales, biases: staging.up.biases,
                    rhsIndices: rhs, transpose: true,
                    groupSize: meta.up.groupSize, bits: meta.up.bits,
                    mode: .affine, sortedIndices: true)
                let activated = qwen4SwiGLU(xGate, xUp)
                let downOut = gatherQuantizedMM(
                    activated, staging.down.weight, scales: staging.down.scales, biases: staging.down.biases,
                    rhsIndices: rhs, transpose: true,
                    groupSize: meta.down.groupSize, bits: meta.down.bits,
                    mode: .affine, sortedIndices: true)
                    .squeezed(axis: 1)

                // Drain intermediate chunk before the next chunk overwrites staging memory.
                if end < missingExperts.count {
                    eval(downOut)
                }
                partOutputs.append(downOut)
                start = end
            }
        }

        guard !partOutputs.isEmpty else {
            return MLXArray.zeros(like: x)
        }

        let allDown = partOutputs.count == 1 ? partOutputs[0] : concatenated(partOutputs, axis: 0)
        var inverseOrder = [Int32](repeating: 0, count: totalPairs)
        for j in 0 ..< outputPairIDs.count {
            inverseOrder[Int(outputPairIDs[j])] = Int32(j)
        }
        let ordered = allDown[MLXArray(inverseOrder)].reshaped(b, l, k, d)
        let routed = (ordered * weights[.ellipsis, .newAxis]).sum(axis: -2).asType(x.dtype)

        if !missingExperts.isEmpty {
            owner?.setLastStagingReader(routed)
        }

        if !usedResidentSlots.isEmpty {
            lock.withLock {
                guard !closed else { return }
                lastReaderEpoch &+= 1
                if lastReaderEpoch == 0 {
                    for i in slotLastReaderEpoch.indices { slotLastReaderEpoch[i] = 0 }
                    lastReaderEpoch = 1
                }
                let currentEpoch = lastReaderEpoch
                lastReader = routed
                for slot in usedResidentSlots {
                    slotLastReaderEpoch[slot] = currentEpoch
                    if isFinalLayer {
                        slotLastReader[slot] = routed
                    }
                }
            }
        }

        owner?.recordExpertStats(
            requests: totalPairs,
            hits: max(0, totalPairs - totalMissExperts),
            misses: totalMissExperts,
            bytesRead: totalBytesRead,
            ioNanoseconds: totalIoNs,
            priorReaderSyncs: stagedPriorSyncs)
        return routed
    }

    // MARK: - Decaying-LFU + Epoch-Aware Victim Selection

    private func pickVictimSlotIfAvailableLocked(
        pinEpoch currentPinEpoch: UInt64,
        allowLastReaderFallback: Bool = true
    ) -> Int? {
        // Tier 1: empty unpinned slot.
        for s in 0 ..< slotCapacity where slotPinnedEpoch[s] != currentPinEpoch && slotToExpert[s] < 0 {
            return s
        }

        // Tier 2: unpinned slot NOT touched by the immediately preceding GPU reader (lowest LFU count, oldest tick tie-break).
        // Tier 3: fallback to unpinned slot touched by lastReader only if no Tier 2 slot exists.
        var tier2Slot = -1
        var tier2Freq = UInt32.max
        var tier2Tick = UInt64.max
        var tier3Slot = -1
        var tier3Freq = UInt32.max
        var tier3Tick = UInt64.max

        let hasActiveLastReader = (lastReader != nil)
        let activeEpoch = lastReaderEpoch

        for s in 0 ..< slotCapacity where slotPinnedEpoch[s] != currentPinEpoch {
            let exp = slotToExpert[s]
            let freq = exp >= 0 ? expertUseCount[exp] : 0
            let tick = lastUsedTick[s]
            let inActiveEpoch = hasActiveLastReader && slotLastReaderEpoch[s] == activeEpoch
            let blockedByOlderFinalReader = !allowLastReaderFallback && isFinalLayer && slotLastReader[s] != nil

            if !inActiveEpoch && !blockedByOlderFinalReader {
                if freq < tier2Freq || (freq == tier2Freq && tick < tier2Tick) {
                    tier2Freq = freq
                    tier2Tick = tick
                    tier2Slot = s
                }
            } else if allowLastReaderFallback {
                if freq < tier3Freq || (freq == tier3Freq && tick < tier3Tick) {
                    tier3Freq = freq
                    tier3Tick = tick
                    tier3Slot = s
                }
            }
        }

        if tier2Slot >= 0 {
            return tier2Slot
        }
        return (allowLastReaderFallback && tier3Slot >= 0) ? tier3Slot : nil
    }

    private func pickVictimSlotLocked(pinEpoch currentPinEpoch: UInt64) -> Int {
        guard let slot = pickVictimSlotIfAvailableLocked(pinEpoch: currentPinEpoch) else {
            preconditionFailure("No unpinned expert slot available (slotCapacity < active experts)")
        }
        return slot
    }

    // MARK: - Shared Math Helper

    private static func computeSwitchGLU(
        x: MLXArray,
        slotIndices: MLXArray,
        weights: MLXArray,
        gate: (MLXArray, MLXArray, MLXArray, Qwen4ProjectionMeta),
        up: (MLXArray, MLXArray, MLXArray, Qwen4ProjectionMeta),
        down: (MLXArray, MLXArray, MLXArray, Qwen4ProjectionMeta)
    ) -> MLXArray {
        var expandedX = MLX.expandedDimensions(x, axes: [-2, -3])
        let doSort = slotIndices.size >= 16
        var idx = slotIndices
        var inverseOrder: MLXArray?

        if doSort {
            let (sx, si, inv) = gatherSort(x: expandedX, indices: slotIndices)
            expandedX = sx
            idx = si
            inverseOrder = inv
        }

        let xGate = gatherQuantizedMM(
            expandedX, gate.0, scales: gate.1, biases: gate.2,
            rhsIndices: idx, transpose: true,
            groupSize: gate.3.groupSize, bits: gate.3.bits,
            mode: .affine, sortedIndices: doSort)
        let xUp = gatherQuantizedMM(
            expandedX, up.0, scales: up.1, biases: up.2,
            rhsIndices: idx, transpose: true,
            groupSize: up.3.groupSize, bits: up.3.bits,
            mode: .affine, sortedIndices: doSort)
        let activated = qwen4SwiGLU(xGate, xUp)
        var out = gatherQuantizedMM(
            activated, down.0, scales: down.1, biases: down.2,
            rhsIndices: idx, transpose: true,
            groupSize: down.3.groupSize, bits: down.3.bits,
            mode: .affine, sortedIndices: doSort)

        if let inverseOrder {
            out = scatterUnsort(x: out, invOrder: inverseOrder, shape: slotIndices.shape)
        }
        let squeezed = MLX.squeezed(out, axis: -2)
        return (squeezed * weights[.ellipsis, .newAxis]).sum(axis: -2).asType(x.dtype)
    }
}

// MARK: - PLE Background Prefetch Handle

private enum Qwen4PreparedPLEPayload: @unchecked Sendable {
    struct FallbackHead {
        let meta: Qwen4NGramHeadMeta
        let uniqueCount: Int
        let inverse: [Int32]
        let weightData: Data
        let scalesData: Data
        let biasesData: Data
    }

    case empty
    case cpuFloats([Float])
    case gpuFallback([FallbackHead])

    func materialize(batch: Int, seqLen: Int, pleEmbedDim: Int, targetDType: DType) -> MLXArray {
        switch self {
        case .empty:
            return MLXArray.zeros([batch, seqLen, pleEmbedDim], dtype: targetDType)
        case .cpuFloats(let floats):
            let arr = floats.withUnsafeBufferPointer { ptr in
                MLXArray(ptr, [batch, seqLen, pleEmbedDim])
            }
            return targetDType == .float32 ? arr : arr.asType(targetDType)
        case .gpuFallback(let heads):
            let totalTokens = batch * seqLen
            var headOutputs: [MLXArray] = []
            headOutputs.reserveCapacity(heads.count)
            for head in heads {
                let u = head.uniqueCount
                let uniqueEmb: MLXArray
                switch head.meta.storage {
                case .quantized(
                    let packedCols, let groupCols, let bits, let groupSize, let scalesDType,
                    _, _, _):
                    let w = MLXArray(head.weightData, [u, packedCols], dtype: .uint32)
                    let s = MLXArray(head.scalesData, [u, groupCols], dtype: scalesDType)
                    let b = MLXArray(head.biasesData, [u, groupCols], dtype: scalesDType)
                    uniqueEmb = dequantized(
                        w, scales: s, biases: b,
                        groupSize: groupSize, bits: bits, mode: .affine)
                case .dense(let weightDType, _):
                    uniqueEmb = MLXArray(head.weightData, [u, head.meta.headDim], dtype: weightDType)
                }
                if u == 1 && totalTokens == 1 {
                    headOutputs.append(uniqueEmb)
                } else {
                    headOutputs.append(uniqueEmb[MLXArray(head.inverse)])
                }
            }
            var combined = concatenated(headOutputs, axis: -1).reshaped(batch, seqLen, pleEmbedDim)
            if combined.dtype != targetDType {
                combined = combined.asType(targetDType)
            }
            return combined
        }
    }
}

final class Qwen4PLEPrefetchHandle: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    private let resultLock = NSLock()
    private var outcome: Result<Qwen4PreparedPLEPayload, Error>?
    private let batch: Int
    private let seqLen: Int
    private let pleEmbedDim: Int
    private let targetDType: DType
    private weak var streamer: Qwen4MoEStreamer?

    init(
        batch: Int,
        seqLen: Int,
        pleEmbedDim: Int,
        targetDType: DType,
        streamer: Qwen4MoEStreamer
    ) {
        self.batch = batch
        self.seqLen = seqLen
        self.pleEmbedDim = pleEmbedDim
        self.targetDType = targetDType
        self.streamer = streamer
    }

    fileprivate func complete(_ result: Result<Qwen4PreparedPLEPayload, Error>) {
        resultLock.withLock {
            outcome = result
        }
        semaphore.signal()
    }

    func wait() -> MLXArray {
        semaphore.wait()
        semaphore.signal()
        let resolved = resultLock.withLock { outcome }
        guard let resolved else {
            return MLXArray.zeros([batch, seqLen, pleEmbedDim], dtype: targetDType)
        }
        switch resolved {
        case .success(let payload):
            return payload.materialize(
                batch: batch,
                seqLen: seqLen,
                pleEmbedDim: pleEmbedDim,
                targetDType: targetDType)
        case .failure(let error):
            streamer?.recordError(error)
            return MLXArray.zeros([batch, seqLen, pleEmbedDim], dtype: targetDType)
        }
    }
}

// MARK: - Qwen4MoEStreamer

final class Qwen4MoEStreamer: @unchecked Sendable {
    private static let activeRegistryLock = NSLock()
    private nonisolated(unsafe) static weak var latestActiveStreamer: Qwen4MoEStreamer?

    static func latestActiveStatsSnapshot() -> Qwen4StreamingStats? {
        let streamer = activeRegistryLock.withLock { latestActiveStreamer }
        return streamer?.statsSnapshot()
    }

    static func resetLatestActiveStats() {
        let streamer = activeRegistryLock.withLock { latestActiveStreamer }
        streamer?.resetStats()
    }

    let config: Qwen4MoEStreamingConfig
    private(set) var residentSlotBytes: UInt64 = 0
    private(set) var isIdentityFullCache: Bool = false

    private let reader: Qwen4ShardReader
    private let numExperts: Int
    private var layerCaches: [Qwen4LayerExpertCache] = []
    private let pleLayers: [Int: [Qwen4NGramHeadMeta]]
    private let visionTensors: [Qwen4VisionTensorMeta]
    private let pleEmbedDim: Int
    private let plePrefetchQueue = DispatchQueue(
        label: "com.mlxchat.qwen4.ple-prefetch",
        qos: .userInitiated)

    private let stateLock = NSLock()
    private var firstError: Error?
    private var isClosed = false

    private let stagingLock = NSLock()
    private var stagingGeometry: Qwen4LayerStagingGeometry?
    private var stagingBuffers: Qwen4LayerSlotBuffers?
    private var stagingSlotCount: Int = 0
    private var lastStagingReader: MLXArray?

    private let statsLock = NSLock()
    private var totalRequests = 0
    private var cacheHits = 0
    private var cacheMisses = 0
    private var bytesRead: UInt64 = 0
    private var ioNanoseconds: UInt64 = 0
    private var priorReaderSyncs = 0
    private var pleIoNanoseconds: UInt64 = 0

    init(
        textConfig: Qwen4MoETextConfiguration,
        streamingConfig: Qwen4MoEStreamingConfig
    ) throws {
        self.config = streamingConfig
        self.numExperts = textConfig.numExperts
        self.pleEmbedDim = textConfig.pleEmbedDim

        let index = try Qwen4SafetensorsIndex.parse(
            modelDirectory: streamingConfig.modelDirectory,
            textConfig: textConfig)
        let reader = try Qwen4ShardReader(shardURLs: index.shardURLs)
        self.reader = reader
        self.pleLayers = index.pleLayers
        self.visionTensors = index.visionTensors

        var caches: [Qwen4LayerExpertCache] = []
        caches.reserveCapacity(textConfig.hiddenLayers)
        var totalBytes: UInt64 = 0
        let lastLayerIndex = textConfig.hiddenLayers - 1

        // Build per-layer caches with weak owner back-reference.
        do {
            for layer in 0 ..< textConfig.hiddenLayers {
                let cache = try Qwen4LayerExpertCache(
                    layer: layer,
                    isFinalLayer: layer == lastLayerIndex,
                    numExperts: textConfig.numExperts,
                    topK: textConfig.numExpertsPerTok,
                    slotCapacity: streamingConfig.expertCacheSlots,
                    meta: index.expertLayers[layer],
                    reader: reader,
                    owner: self)
                if layer == 0 {
                    try cache.verifyZeroCopyAliasing()
                }
                totalBytes += cache.residentBytes
                caches.append(cache)
            }
            for cache in caches {
                try cache.preloadAllExpertsIfIdentity()
            }
        } catch {
            for c in caches { c.close() }
            reader.close()
            throw error
        }

        self.layerCaches = caches
        self.residentSlotBytes = totalBytes
        self.isIdentityFullCache = caches.allSatisfy(\.isIdentityFullCache)
        Self.activeRegistryLock.withLock {
            Self.latestActiveStreamer = self
        }
    }

    deinit {
        close()
    }

    func close() {
        let shouldClose = stateLock.withLock { () -> Bool in
            guard !isClosed else { return false }
            isClosed = true
            return true
        }
        guard shouldClose else { return }
        for cache in layerCaches {
            cache.close()
        }
        let (priorStagingReader, retainedStaging): (MLXArray?, Qwen4LayerSlotBuffers?) =
            stagingLock.withLock {
                let r = lastStagingReader
                let b = stagingBuffers
                lastStagingReader = nil
                stagingBuffers = nil
                stagingGeometry = nil
                stagingSlotCount = 0
                return (r, b)
            }
        if let priorStagingReader {
            eval(priorStagingReader)
        }
        _ = retainedStaging
        reader.close()
    }

    fileprivate func acquireStagingBuffer(
        for meta: Qwen4LayerExpertsMeta,
        slotCapacity: Int
    ) throws -> (buffers: Qwen4LayerSlotBuffers, slotCount: Int) {
        if stateLock.withLock({ isClosed }) {
            throw Qwen4MoEStreamingError.ioError(path: "closed-streamer", errno: EBADF)
        }

        let (priorReader, retainedBuffers): (MLXArray?, Qwen4LayerSlotBuffers?) = stagingLock.withLock {
            let r = lastStagingReader
            lastStagingReader = nil
            return (r, stagingBuffers)
        }
        if let priorReader {
            eval(priorReader)
        }
        _ = retainedBuffers

        let targetSlots = max(1, min(numExperts, max(slotCapacity, 64)))
        let currentGeometry = Qwen4LayerStagingGeometry(meta)

        return try stagingLock.withLock {
            guard !stateLock.withLock({ isClosed }) else {
                throw Qwen4MoEStreamingError.ioError(path: "closed-streamer", errno: EBADF)
            }
            if let existing = stagingBuffers,
               stagingGeometry == currentGeometry,
               stagingSlotCount == targetSlots
            {
                return (existing, stagingSlotCount)
            }
            let fresh = try Qwen4LayerSlotBuffers(slotCount: targetSlots, meta: meta)
            try fresh.verifyZeroCopyAliasing()
            stagingBuffers = fresh
            stagingGeometry = currentGeometry
            stagingSlotCount = targetSlots
            return (fresh, targetSlots)
        }
    }

    fileprivate func setLastStagingReader(_ reader: MLXArray) {
        stagingLock.withLock {
            guard !stateLock.withLock({ isClosed }) else { return }
            lastStagingReader = reader
        }
    }

    func recordError(_ error: Error) {
        stateLock.withLock {
            if firstError == nil {
                firstError = error
            }
        }
    }

    func consumeError() -> Error? {
        stateLock.withLock {
            let err = firstError
            firstError = nil
            return err
        }
    }

    fileprivate func recordExpertStats(
        requests: Int,
        hits: Int,
        misses: Int,
        bytesRead: UInt64,
        ioNanoseconds: UInt64,
        priorReaderSyncs: Int
    ) {
        statsLock.withLock {
            self.totalRequests += requests
            self.cacheHits += hits
            self.cacheMisses += misses
            self.bytesRead &+= bytesRead
            self.ioNanoseconds &+= ioNanoseconds
            self.priorReaderSyncs += priorReaderSyncs
        }
    }

    private func recordPLEStats(bytesRead: UInt64, ioNanoseconds: UInt64) {
        statsLock.withLock {
            self.bytesRead &+= bytesRead
            self.pleIoNanoseconds &+= ioNanoseconds
        }
    }

    func statsSnapshot() -> Qwen4StreamingStats {
        statsLock.withLock {
            Qwen4StreamingStats(
                totalRequests: totalRequests,
                cacheHits: cacheHits,
                cacheMisses: cacheMisses,
                bytesRead: bytesRead,
                ioNanoseconds: ioNanoseconds,
                priorReaderSyncs: priorReaderSyncs,
                pleIoNanoseconds: pleIoNanoseconds,
                residentSlotBytes: residentSlotBytes)
        }
    }

    func resetStats() {
        statsLock.withLock {
            totalRequests = 0
            cacheHits = 0
            cacheMisses = 0
            bytesRead = 0
            ioNanoseconds = 0
            priorReaderSyncs = 0
            pleIoNanoseconds = 0
        }
    }

    // MARK: - Lazy On-Demand Vision Tower Weight Loading

    func loadVisionWeights(inChannels: Int) throws -> [String: MLXArray] {
        let closedNow = stateLock.withLock { isClosed }
        guard !closedNow else {
            throw Qwen4MoEStreamingError.ioError(path: "closed-streamer", errno: EBADF)
        }
        guard !visionTensors.isEmpty else {
            throw Qwen4MoEVisionError.missingVisionTower
        }

        let maxBatchBytes = 128 * 1024 * 1024
        var weights: [String: MLXArray] = [:]
        weights.reserveCapacity(visionTensors.count)

        var idx = 0
        while idx < visionTensors.count {
            var batchEnd = idx
            var batchBytes = 0
            var offsets: [Int] = []
            offsets.reserveCapacity(64)

            while batchEnd < visionTensors.count {
                let meta = visionTensors[batchEnd]
                let len = Int(meta.byteLength)
                let alignedOffset = (batchBytes + 15) & ~15
                if batchEnd > idx && alignedOffset + len > maxBatchBytes {
                    break
                }
                offsets.append(alignedOffset)
                batchBytes = alignedOffset + len
                batchEnd += 1
            }

            let staging = UnsafeMutableRawBufferPointer.allocate(
                byteCount: max(16, batchBytes), alignment: 64)
            defer { staging.deallocate() }
            let base = staging.baseAddress!

            var tasks: [Qwen4ShardReader.ReadTask] = []
            tasks.reserveCapacity(batchEnd - idx)
            for local in 0 ..< (batchEnd - idx) {
                let meta = visionTensors[idx + local]
                let len = Int(meta.byteLength)
                guard len > 0 else { continue }
                tasks.append(
                    Qwen4ShardReader.ReadTask(
                        shardIndex: meta.shardIndex,
                        fileOffset: meta.fileOffset,
                        byteCount: len,
                        destination: base.advanced(by: offsets[local])))
            }

            if !tasks.isEmpty {
                _ = try reader.readSlices(tasks)
            }

            for local in 0 ..< (batchEnd - idx) {
                let meta = visionTensors[idx + local]
                let len = Int(meta.byteLength)
                let sliceData = len > 0
                    ? Data(bytesNoCopy: base.advanced(by: offsets[local]), count: len, deallocator: .none)
                    : Data()
                var array = MLXArray(sliceData, meta.shape, dtype: meta.dtype)
                if meta.canonicalKey == "patch_embed.proj.weight" {
                    array = Qwen4MoEVisionModel.sanitizePatchEmbedWeight(
                        array, inChannels: inChannels)
                }
                weights[meta.canonicalKey] = array
            }

            idx = batchEnd
        }

        return weights
    }

    // MARK: - Expert Forward

    func forwardExperts(
        layer: Int,
        x: MLXArray,
        indices: MLXArray,
        weights: MLXArray,
        onBeforeIO: (() -> Void)? = nil
    ) -> MLXArray {
        guard layerCaches.indices.contains(layer) else {
            recordError(
                Qwen4MoEStreamingError.invalidConfiguration("Expert layer \(layer) out of range"))
            return MLXArray.zeros(like: x)
        }
        do {
            return try layerCaches[layer].forward(
                x, indices: indices, weights: weights, onBeforeIO: onBeforeIO)
        } catch {
            recordError(error)
            return MLXArray.zeros(like: x)
        }
    }

    // MARK: - Zero-Sync CPU PLE Lookup, CPU Dequantization & Background Prefetch

    /// Starts asynchronous background SSD `pread` + CPU dequantization for a PLE layer.
    /// No MLX graph operations run on the background queue; `handle.wait()` materializes
    /// the ready `[Float]` buffer into a single `MLXArray` on the caller's thread.
    func startPLEPrefetch(
        layer: Int,
        hashedFlat: [Int64],
        batch: Int,
        seqLen: Int,
        headsCount: Int,
        targetDType: DType
    ) -> Qwen4PLEPrefetchHandle {
        let handle = Qwen4PLEPrefetchHandle(
            batch: batch,
            seqLen: seqLen,
            pleEmbedDim: pleEmbedDim,
            targetDType: targetDType,
            streamer: self)
        plePrefetchQueue.async { [self] in
            do {
                let payload = try self.fetchAndPreparePLE(
                    layer: layer,
                    hashedFlat: hashedFlat,
                    batch: batch,
                    seqLen: seqLen,
                    headsCount: headsCount)
                handle.complete(.success(payload))
            } catch {
                handle.complete(.failure(error))
            }
        }
        return handle
    }

    /// Synchronous zero-GPU-barrier PLE lookup from CPU-computed hashed indices.
    func lookupNGramCPU(
        layer: Int,
        hashedFlat: [Int64],
        batch: Int,
        seqLen: Int,
        headsCount: Int,
        targetDType: DType
    ) -> MLXArray {
        do {
            let payload = try fetchAndPreparePLE(
                layer: layer,
                hashedFlat: hashedFlat,
                batch: batch,
                seqLen: seqLen,
                headsCount: headsCount)
            return payload.materialize(
                batch: batch,
                seqLen: seqLen,
                pleEmbedDim: pleEmbedDim,
                targetDType: targetDType)
        } catch {
            recordError(error)
            return MLXArray.zeros([batch, seqLen, pleEmbedDim], dtype: targetDType)
        }
    }

    /// Fallback for masked/batched-lengths callers that pass an `MLXArray` of hashed indices.
    func lookupNGram(layer: Int, hashed: MLXArray, targetDType: DType) -> MLXArray {
        let b = hashed.dim(0)
        let l = hashed.dim(1)
        let headsCount = hashed.dim(2)
        let totalTokens = b * l
        guard totalTokens > 0 else {
            return MLXArray.zeros([b, l, pleEmbedDim], dtype: targetDType)
        }
        let hashedI64 = hashed.dtype == .int64 ? hashed : hashed.asType(.int64)
        eval(hashedI64)
        let raw = hashedI64.asData(access: .noCopyIfContiguous)
        let expectedCount = totalTokens * headsCount
        let flat: [Int64]
        if raw.data.count >= expectedCount * MemoryLayout<Int64>.stride {
            flat = raw.data.withUnsafeBytes { buf in
                Array(buf.bindMemory(to: Int64.self).prefix(expectedCount))
            }
        } else {
            flat = hashedI64.asArray(Int64.self)
        }
        return lookupNGramCPU(
            layer: layer,
            hashedFlat: flat,
            batch: b,
            seqLen: l,
            headsCount: headsCount,
            targetDType: targetDType)
    }

    private func fetchAndPreparePLE(
        layer: Int,
        hashedFlat: [Int64],
        batch: Int,
        seqLen: Int,
        headsCount: Int
    ) throws -> Qwen4PreparedPLEPayload {
        let totalTokens = batch * seqLen
        guard totalTokens > 0 else { return .empty }

        guard let headMetas = pleLayers[layer], headMetas.count == headsCount else {
            throw Qwen4MoEStreamingError.invalidConfiguration(
                "Missing PLE n-gram metadata for layer \(layer)")
        }
        let closedNow = stateLock.withLock { isClosed }
        guard !closedNow else {
            throw Qwen4MoEStreamingError.ioError(path: "closed-streamer", errno: EBADF)
        }
        guard hashedFlat.count == totalTokens * headsCount else {
            throw Qwen4MoEStreamingError.invalidConfiguration(
                "PLE hashed shape mismatch: \(hashedFlat.count) != \(totalTokens * headsCount)")
        }

        struct HeadPlan {
            let meta: Qwen4NGramHeadMeta
            let uniqueRows: [Int64]
            let inverse: [Int32]
            let wOffset: Int
            let wBytes: Int
            let sOffset: Int
            let sBytes: Int
            let bOffset: Int
            let bBytes: Int
        }

        var plans: [HeadPlan] = []
        plans.reserveCapacity(headsCount)
        var allCPUCompatible = true
        var stagingOffset = 0

        for h in 0 ..< headsCount {
            let meta = headMetas[h]
            let uniqueRows: [Int64]
            let inverse: [Int32]

            if totalTokens == 1 {
                let row = hashedFlat[h]
                guard row >= 0, row < Int64(meta.vocabSize) else {
                    throw Qwen4MoEStreamingError.invalidConfiguration(
                        "PLE n-gram row \(row) out of bounds for head \(h) (vocab=\(meta.vocabSize))")
                }
                uniqueRows = [row]
                inverse = []
            } else {
                var rowToUnique: [Int64: Int32] = [:]
                rowToUnique.reserveCapacity(totalTokens)
                var rows: [Int64] = []
                rows.reserveCapacity(totalTokens)
                for t in 0 ..< totalTokens {
                    let row = hashedFlat[t * headsCount + h]
                    guard row >= 0, row < Int64(meta.vocabSize) else {
                        throw Qwen4MoEStreamingError.invalidConfiguration(
                            "PLE n-gram row \(row) out of bounds for head \(h) (vocab=\(meta.vocabSize))")
                    }
                    if rowToUnique[row] == nil {
                        rowToUnique[row] = Int32(rows.count)
                        rows.append(row)
                    }
                }
                if rows.count > 1 {
                    rows.sort()
                    for (idx, row) in rows.enumerated() {
                        rowToUnique[row] = Int32(idx)
                    }
                }
                var inv = [Int32](repeating: 0, count: totalTokens)
                for t in 0 ..< totalTokens {
                    inv[t] = rowToUnique[hashedFlat[t * headsCount + h]]!
                }
                uniqueRows = rows
                inverse = inv
            }

            let u = uniqueRows.count
            let wOffset: Int
            let wBytes: Int
            let sOffset: Int
            let sBytes: Int
            let bOffset: Int
            let bBytes: Int

            switch meta.storage {
            case .quantized(_, _, let bits, _, _, let wSlice, let sSlice, let bSlice):
                if bits != 2 && bits != 4 && bits != 8 {
                    allCPUCompatible = false
                }
                wOffset = (stagingOffset + 15) & ~15
                wBytes = u * Int(wSlice.perRowBytes)
                stagingOffset = wOffset + wBytes
                sOffset = (stagingOffset + 15) & ~15
                sBytes = u * Int(sSlice.perRowBytes)
                stagingOffset = sOffset + sBytes
                bOffset = (stagingOffset + 15) & ~15
                bBytes = u * Int(bSlice.perRowBytes)
                stagingOffset = bOffset + bBytes
            case .dense(_, let wSlice):
                wOffset = (stagingOffset + 15) & ~15
                wBytes = u * Int(wSlice.perRowBytes)
                stagingOffset = wOffset + wBytes
                sOffset = 0
                sBytes = 0
                bOffset = 0
                bBytes = 0
            }

            plans.append(
                HeadPlan(
                    meta: meta,
                    uniqueRows: uniqueRows,
                    inverse: inverse,
                    wOffset: wOffset,
                    wBytes: wBytes,
                    sOffset: sOffset,
                    sBytes: sBytes,
                    bOffset: bOffset,
                    bBytes: bBytes))
        }

        let staging = UnsafeMutableRawBufferPointer.allocate(
            byteCount: max(16, stagingOffset), alignment: 64)
        defer { staging.deallocate() }
        let base = staging.baseAddress!

        var tasks: [Qwen4ShardReader.ReadTask] = []
        tasks.reserveCapacity(headsCount * 3 * max(1, totalTokens))

        for plan in plans {
            switch plan.meta.storage {
            case .quantized(_, _, _, _, _, let wSlice, let sSlice, let bSlice):
                let wBase = base.advanced(by: plan.wOffset)
                let sBase = base.advanced(by: plan.sOffset)
                let bBase = base.advanced(by: plan.bOffset)
                let wStride = wSlice.perRowBytes
                let sStride = sSlice.perRowBytes
                let bStride = bSlice.perRowBytes
                for (uIdx, row) in plan.uniqueRows.enumerated() {
                    let r = UInt64(row)
                    tasks.append(
                        Qwen4ShardReader.ReadTask(
                            shardIndex: wSlice.shardIndex,
                            fileOffset: wSlice.baseFileOffset + r * wStride,
                            byteCount: Int(wStride),
                            destination: wBase.advanced(by: uIdx * Int(wStride))))
                    tasks.append(
                        Qwen4ShardReader.ReadTask(
                            shardIndex: sSlice.shardIndex,
                            fileOffset: sSlice.baseFileOffset + r * sStride,
                            byteCount: Int(sStride),
                            destination: sBase.advanced(by: uIdx * Int(sStride))))
                    tasks.append(
                        Qwen4ShardReader.ReadTask(
                            shardIndex: bSlice.shardIndex,
                            fileOffset: bSlice.baseFileOffset + r * bStride,
                            byteCount: Int(bStride),
                            destination: bBase.advanced(by: uIdx * Int(bStride))))
                }
            case .dense(_, let wSlice):
                let wBase = base.advanced(by: plan.wOffset)
                let wStride = wSlice.perRowBytes
                for (uIdx, row) in plan.uniqueRows.enumerated() {
                    tasks.append(
                        Qwen4ShardReader.ReadTask(
                            shardIndex: wSlice.shardIndex,
                            fileOffset: wSlice.baseFileOffset + UInt64(row) * wStride,
                            byteCount: Int(wStride),
                            destination: wBase.advanced(by: uIdx * Int(wStride))))
                }
            }
        }

        let t0 = DispatchTime.now().uptimeNanoseconds
        let readBytes = try reader.readSlices(tasks)

        if allCPUCompatible {
            var outputFloats = [Float](repeating: 0, count: totalTokens * pleEmbedDim)
            outputFloats.withUnsafeMutableBufferPointer { outBuf in
                let outPtr = outBuf.baseAddress!
                var headDimOffset = 0
                var uniqueScratch: [Float] = []

                for plan in plans {
                    let headDim = plan.meta.headDim
                    let u = plan.uniqueRows.count

                    if totalTokens == 1 {
                        Self.dequantizeOrDecodeRows(
                            storage: plan.meta.storage,
                            headDim: headDim,
                            rowCount: 1,
                            wBase: base.advanced(by: plan.wOffset),
                            sBase: base.advanced(by: plan.sOffset),
                            bBase: base.advanced(by: plan.bOffset),
                            dst: outPtr.advanced(by: headDimOffset))
                    } else {
                        let needed = u * headDim
                        if uniqueScratch.count < needed {
                            uniqueScratch = [Float](repeating: 0, count: needed)
                        }
                        uniqueScratch.withUnsafeMutableBufferPointer { scratchBuf in
                            let scratchPtr = scratchBuf.baseAddress!
                            Self.dequantizeOrDecodeRows(
                                storage: plan.meta.storage,
                                headDim: headDim,
                                rowCount: u,
                                wBase: base.advanced(by: plan.wOffset),
                                sBase: base.advanced(by: plan.sOffset),
                                bBase: base.advanced(by: plan.bOffset),
                                dst: scratchPtr)
                            let copyBytes = headDim * MemoryLayout<Float>.stride
                            for t in 0 ..< totalTokens {
                                let srcRow = Int(plan.inverse[t])
                                memcpy(
                                    outPtr.advanced(by: t * pleEmbedDim + headDimOffset),
                                    scratchPtr.advanced(by: srcRow * headDim),
                                    copyBytes)
                            }
                        }
                    }
                    headDimOffset += headDim
                }
            }

            let t1 = DispatchTime.now().uptimeNanoseconds
            recordPLEStats(bytesRead: readBytes, ioNanoseconds: t1 &- t0)
            return .cpuFloats(outputFloats)
        } else {
            var fallbackHeads: [Qwen4PreparedPLEPayload.FallbackHead] = []
            fallbackHeads.reserveCapacity(plans.count)
            for plan in plans {
                let wData = Data(bytes: base.advanced(by: plan.wOffset), count: plan.wBytes)
                let sData = plan.sBytes > 0
                    ? Data(bytes: base.advanced(by: plan.sOffset), count: plan.sBytes) : Data()
                let bData = plan.bBytes > 0
                    ? Data(bytes: base.advanced(by: plan.bOffset), count: plan.bBytes) : Data()
                fallbackHeads.append(
                    Qwen4PreparedPLEPayload.FallbackHead(
                        meta: plan.meta,
                        uniqueCount: plan.uniqueRows.count,
                        inverse: totalTokens == 1 ? [0] : plan.inverse,
                        weightData: wData,
                        scalesData: sData,
                        biasesData: bData))
            }
            let t1 = DispatchTime.now().uptimeNanoseconds
            recordPLEStats(bytesRead: readBytes, ioNanoseconds: t1 &- t0)
            return .gpuFallback(fallbackHeads)
        }
    }

    // MARK: - CPU Affine Dequantization & Dense Row Decoding

    @inline(__always)
    private static func bfloat16ToFloat(_ raw: UInt16) -> Float {
        Float(bitPattern: UInt32(raw) << 16)
    }

    @inline(__always)
    private static func float16ToFloat(_ raw: UInt16) -> Float {
        Float(Float16(bitPattern: raw))
    }

    @inline(__always)
    private static func readFloatScalar(
        from base: UnsafeRawPointer,
        index: Int,
        dtype: DType
    ) -> Float {
        switch dtype {
        case .bfloat16:
            return bfloat16ToFloat(base.assumingMemoryBound(to: UInt16.self)[index])
        case .float16:
            return float16ToFloat(base.assumingMemoryBound(to: UInt16.self)[index])
        case .float32:
            return base.assumingMemoryBound(to: Float.self)[index]
        default:
            return 0
        }
    }

    private static func dequantizeOrDecodeRows(
        storage: Qwen4NGramHeadStorage,
        headDim: Int,
        rowCount: Int,
        wBase: UnsafeRawPointer,
        sBase: UnsafeRawPointer,
        bBase: UnsafeRawPointer,
        dst: UnsafeMutablePointer<Float>
    ) {
        switch storage {
        case .dense(let weightDType, _):
            let total = rowCount * headDim
            switch weightDType {
            case .bfloat16:
                let src = wBase.assumingMemoryBound(to: UInt16.self)
                for i in 0 ..< total {
                    dst[i] = bfloat16ToFloat(src[i])
                }
            case .float16:
                let src = wBase.assumingMemoryBound(to: UInt16.self)
                for i in 0 ..< total {
                    dst[i] = float16ToFloat(src[i])
                }
            case .float32:
                memcpy(dst, wBase, total * MemoryLayout<Float>.stride)
            default:
                break
            }

        case .quantized(
            let packedCols, let groupCols, let bits, let groupSize, let scalesDType,
            _, _, _):
            let wPtr = wBase.assumingMemoryBound(to: UInt32.self)
            let valsPerWord = 32 / bits
            let wordsPerGroup = groupSize / valsPerWord

            if bits == 4 {
                for r in 0 ..< rowCount {
                    let rowOutBase = r * headDim
                    let rowWBase = r * packedCols
                    let rowSBase = r * groupCols
                    for g in 0 ..< groupCols {
                        let scale = readFloatScalar(from: sBase, index: rowSBase + g, dtype: scalesDType)
                        let bias = readFloatScalar(from: bBase, index: rowSBase + g, dtype: scalesDType)
                        let groupOutBase = rowOutBase + g * groupSize
                        let groupWBase = rowWBase + g * wordsPerGroup
                        for wOff in 0 ..< wordsPerGroup {
                            let word = wPtr[groupWBase + wOff]
                            let outIdx = groupOutBase + wOff * 8
                            dst[outIdx + 0] = Float(word & 0xF) * scale + bias
                            dst[outIdx + 1] = Float((word >> 4) & 0xF) * scale + bias
                            dst[outIdx + 2] = Float((word >> 8) & 0xF) * scale + bias
                            dst[outIdx + 3] = Float((word >> 12) & 0xF) * scale + bias
                            dst[outIdx + 4] = Float((word >> 16) & 0xF) * scale + bias
                            dst[outIdx + 5] = Float((word >> 20) & 0xF) * scale + bias
                            dst[outIdx + 6] = Float((word >> 24) & 0xF) * scale + bias
                            dst[outIdx + 7] = Float((word >> 28) & 0xF) * scale + bias
                        }
                    }
                }
            } else {
                let mask: UInt32 = (UInt32(1) << UInt32(bits)) - 1
                let shiftBits = UInt32(bits)
                for r in 0 ..< rowCount {
                    let rowOutBase = r * headDim
                    let rowWBase = r * packedCols
                    let rowSBase = r * groupCols
                    for g in 0 ..< groupCols {
                        let scale = readFloatScalar(from: sBase, index: rowSBase + g, dtype: scalesDType)
                        let bias = readFloatScalar(from: bBase, index: rowSBase + g, dtype: scalesDType)
                        let groupOutBase = rowOutBase + g * groupSize
                        let groupWBase = rowWBase + g * wordsPerGroup
                        for wOff in 0 ..< wordsPerGroup {
                            var word = wPtr[groupWBase + wOff]
                            let outIdx = groupOutBase + wOff * valsPerWord
                            for j in 0 ..< valsPerWord {
                                dst[outIdx + j] = Float(word & mask) * scale + bias
                                word >>= shiftBits
                            }
                        }
                    }
                }
            }
        }
    }
}
