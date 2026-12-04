import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

/// A validated speculative-decoding setup ready for `ChatSession`.
struct ResolvedSpeculativeDecoding: Sendable {
    let id: String
    let config: SpeculativeDecodingConfig
    let requiresSharedTargetKV: Bool
    let isStatefulMTP: Bool
}

/// Local speculative-decoding candidate for a loaded main model.
enum SpeculativeCandidate: Equatable, Sendable {
    case mtp(
        repoID: String,
        blockSize: Int,
        useVisionLanguageFactory: Bool,
        requiresSharedTargetKV: Bool,
        isStatefulMTP: Bool)
    case embeddedMTP(blockSize: Int, useVisionLanguageFactory: Bool)
    case draftModel(repoID: String, estimatedBytes: Int, numDraftTokens: Int)
}

/// Registers built-in MTP drafter types and resolves local-only speculative
/// decoding configurations (official MTP drafters or tokenizer-verified
/// same-family draft models). Never triggers network downloads.
enum SpeculativeDecodingResolver {
    private actor RegistrationGate {
        private var task: Task<Void, Never>?

        func registerIfNeeded() async {
            if let task {
                await task.value
                return
            }
            let newTask = Task {
                await LFM2DSparkRegistration.register()
                await Qwen35TextMTPRegistration.register()
                await Qwen35VLMMTPRegistration.register()
                await Gemma4AssistantRegistration.register()
            }
            task = newTask
            await newTask.value
        }
    }

    private struct UncheckedBox<T>: @unchecked Sendable {
        let value: T
    }

    private static let registrationGate = RegistrationGate()
    private static let maxSafetensorsHeaderBytes: UInt64 = 64 * 1024 * 1024
    private static let tokenizerProbeText =
        "Hello, world! 2 + 2 = 4\nfunc f(x: Int) -> Int { x + 1 }"

    /// Idempotently registers `mlx-swift-lm` built-in MTP drafter architectures.
    static func registerDrafters() async {
        await registrationGate.registerIfNeeded()
    }

    /// Ordered speculative candidates for `model`. Excludes SSD-streamed models
    /// and the Inkling 2 family.
    static func candidates(
        for model: CatalogModel,
        localDirectory: URL
    ) -> [SpeculativeCandidate] {
        guard !model.backend.isSSDStreamed,
              !ModelCatalog.isInkling2Family(model.huggingFaceRepoID)
        else { return [] }

        let lower = model.huggingFaceRepoID.lowercased()
        switch lower {
        case "mlx-community/gemma-4-26b-a4b-it-4bit",
             "mlx-community/gemma-4-26b-a4b-it-qat-4bit":
            return [
                .mtp(
                    repoID: "mlx-community/gemma-4-26B-A4B-it-assistant-bf16",
                    blockSize: 4,
                    useVisionLanguageFactory: false,
                    requiresSharedTargetKV: true,
                    isStatefulMTP: false),
            ]
        case "liquidai/lfm2.5-2.6b-mlx",
             "mlx-community/lfm2.5-2.6b-bf16":
            return [
                .mtp(
                    repoID: "LiquidAI/LFM2.5-2.6B-DSpark",
                    blockSize: 8,
                    useVisionLanguageFactory: false,
                    requiresSharedTargetKV: false,
                    isStatefulMTP: true),
            ]
        case "mlx-community/qwen3-4b-4bit":
            return [
                .draftModel(
                    repoID: "mlx-community/Qwen3-0.6B-4bit",
                    estimatedBytes: 370_000_000,
                    numDraftTokens: 5),
            ]
        case "mlx-community/meta-llama-3.1-8b-instruct-4bit":
            return [
                .draftModel(
                    repoID: "mlx-community/Llama-3.2-3B-Instruct-4bit",
                    estimatedBytes: 1_950_000_000,
                    numDraftTokens: 5),
            ]
        default:
            break
        }

        if lower.contains("qwen3.5")
            || lower.contains("qwen3.6")
            || lower.contains("qwen3.8")
            || lower.contains("ornith-1.5")
        {
            var result: [SpeculativeCandidate] = []
            if hasEmbeddedMTPTensors(in: localDirectory) {
                result.append(
                    .embeddedMTP(
                        blockSize: 2,
                        useVisionLanguageFactory: model.supportsVision))
            }
            if lower == "mlx-community/qwen3.5-9b-4bit" {
                result.append(
                    .draftModel(
                        repoID: "mlx-community/Qwen3.5-2B-4bit",
                        estimatedBytes: 1_850_000_000,
                        numDraftTokens: 5))
            }
            return result
        }

        return []
    }

    /// Returns true when the highest-priority locally installed speculative candidate
    /// requires sharing the target model's uncompressed KV cache (disabling TurboQuant).
    static func activeRequiresSharedTargetKV(
        for model: CatalogModel,
        enabled: Bool,
        directoryLookup: (String) -> URL? = { ModelStore.localMLXModelDirectory(for: $0) }
    ) -> Bool {
        guard enabled else { return false }
        let localDirectory = directoryLookup(model.huggingFaceRepoID)
        let probeDirectory = localDirectory ?? URL(fileURLWithPath: "/nonexistent")
        for candidate in candidates(for: model, localDirectory: probeDirectory) {
            switch candidate {
            case .mtp(let repoID, _, _, let requiresSharedTargetKV, _):
                if directoryLookup(repoID) != nil {
                    return requiresSharedTargetKV
                }
            case .embeddedMTP:
                if localDirectory != nil {
                    return false
                }
            case .draftModel(let repoID, _, _):
                if directoryLookup(repoID) != nil {
                    return false
                }
            }
        }
        return false
    }

    /// Single-source-of-truth status caption for Settings → Performance.
    static func statusDescription(
        for model: CatalogModel?,
        enabled: Bool,
        isAppleIntelligence: Bool = false,
        directoryLookup: (String) -> URL? = { ModelStore.localMLXModelDirectory(for: $0) }
    ) -> String {
        if isAppleIntelligence {
            return "Not used by Apple Intelligence."
        }
        guard let model else {
            return "Uses a local draft or multi-token model when installed."
        }
        if model.backend.isSSDStreamed {
            return "Not used by SSD-streamed models (\(model.pickerDisplayName))."
        }
        if ModelCatalog.isInkling2Family(model.huggingFaceRepoID) {
            return "Not used by \(model.displayName)."
        }
        let localDirectory = directoryLookup(model.huggingFaceRepoID)
        let probeDirectory = localDirectory ?? URL(fileURLWithPath: "/nonexistent")
        let candidateList = candidates(for: model, localDirectory: probeDirectory)
        guard !candidateList.isEmpty else {
            return "No compatible draft or MTP model available for \(model.displayName)."
        }
        guard enabled else {
            return "Off for \(model.displayName)."
        }
        let hasInstalledCandidate = candidateList.contains { candidate in
            switch candidate {
            case .embeddedMTP:
                return localDirectory != nil
            case .mtp(let repoID, _, _, _, _), .draftModel(let repoID, _, _):
                return directoryLookup(repoID) != nil
            }
        }
        if hasInstalledCandidate {
            return "Active for \(model.displayName)."
        }
        return "Ready for \(model.displayName) once a compatible local draft model is installed."
    }

    /// Inspects safetensors metadata (never materializing tensor weights) to
    /// detect embedded `"mtp."` or `"model.mtp."` tensors in `directory`.
    static func hasEmbeddedMTPTensors(in directory: URL) -> Bool {
        let fileManager = FileManager.default
        let indexURL = directory.appendingPathComponent("model.safetensors.index.json")
        if fileManager.fileExists(atPath: indexURL.path) {
            guard let data = try? Data(contentsOf: indexURL),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let weightMap = object["weight_map"] as? [String: Any]
            else { return false }
            return weightMap.keys.contains(where: isMTPTensorName)
        }

        guard let entries = try? fileManager.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: [.isRegularFileKey],
            options: [.skipsHiddenFiles])
        else { return false }

        let safetensorsFiles = entries
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }

        for fileURL in safetensorsFiles {
            if safetensorsHeaderContainsMTP(at: fileURL) {
                return true
            }
        }
        return false
    }

    /// Verifies that a draft model tokenizer produces the same EOS token ID and
    /// identical token IDs on a representative text/code probe.
    static func areTokenizersCompatible(
        main: any Tokenizer,
        draft: any Tokenizer
    ) -> Bool {
        guard main.eosTokenId == draft.eosTokenId else { return false }
        let mainTokens = main.encode(text: tokenizerProbeText)
        let draftTokens = draft.encode(text: tokenizerProbeText)
        return !mainTokens.isEmpty && mainTokens == draftTokens
    }

    /// Resolves the first locally available, validated speculative candidate.
    /// Returns `nil` when disabled, unavailable, over memory budget, or
    /// incompatible. Never downloads from the network.
    static func resolve(
        for model: CatalogModel,
        localDirectory: URL,
        mainContainer: ModelContainer,
        mainWeightBytes: Int,
        enabled: Bool,
        directoryLookup: (String) -> URL? = { ModelStore.localMLXModelDirectory(for: $0) }
    ) async -> ResolvedSpeculativeDecoding? {
        guard enabled else { return nil }
        let candidateList = candidates(for: model, localDirectory: localDirectory)
        guard !candidateList.isEmpty else { return nil }

        await registerDrafters()

        for candidate in candidateList {
            if Task.isCancelled { return nil }
            switch candidate {
            case .mtp(
                let repoID,
                let blockSize,
                let useVisionLanguageFactory,
                let requiresSharedTargetKV,
                let isStatefulMTP
            ):
                guard let drafterDir = directoryLookup(repoID) else { continue }
                if let resolved = await loadMTP(
                    idPrefix: "mtp:\(repoID)",
                    directory: drafterDir,
                    blockSize: blockSize,
                    useVisionLanguageFactory: useVisionLanguageFactory,
                    requiresSharedTargetKV: requiresSharedTargetKV,
                    isStatefulMTP: isStatefulMTP,
                    mainContainer: mainContainer)
                {
                    return resolved
                }

            case .embeddedMTP(let blockSize, let useVisionLanguageFactory):
                if let resolved = await loadMTP(
                    idPrefix: "embedded-mtp:\(model.huggingFaceRepoID)",
                    directory: localDirectory,
                    blockSize: blockSize,
                    useVisionLanguageFactory: useVisionLanguageFactory,
                    requiresSharedTargetKV: false,
                    isStatefulMTP: false,
                    mainContainer: mainContainer)
                {
                    return resolved
                }

            case .draftModel(let repoID, let estimatedBytes, let numDraftTokens):
                guard let draftDir = directoryLookup(repoID) else { continue }
                let memoryEvaluation = SpeculativeDecodingMemoryPolicy.recommendedWorkingSet
                    .evaluate(
                        mainModelBytes: mainWeightBytes,
                        draftModelBytes: estimatedBytes)
                guard memoryEvaluation.shouldUseSpeculativeDecoding else { continue }
                do {
                    let draftContainer = try await withError {
                        try await LLMModelFactory.shared.loadContainer(
                            from: HubDownloader(ModelStore.hubClient),
                            using: HuggingFaceTokenizerLoader(),
                            configuration: ModelConfiguration(directory: draftDir))
                    }
                    let mainTokenizer = await mainContainer.tokenizer
                    let draftTokenizer = await draftContainer.tokenizer
                    guard areTokenizersCompatible(main: mainTokenizer, draft: draftTokenizer) else {
                        continue
                    }
                    let config = SpeculativeDecodingConfig(
                        draftModel: draftContainer,
                        numDraftTokens: numDraftTokens,
                        memoryPolicy: .recommendedWorkingSet)
                    return ResolvedSpeculativeDecoding(
                        id: "draft:\(repoID):\(numDraftTokens)",
                        config: config,
                        requiresSharedTargetKV: false,
                        isStatefulMTP: false)
                } catch {
                    continue
                }
            }
        }
        return nil
    }

    // MARK: - Private helpers

    private static func loadMTP(
        idPrefix: String,
        directory: URL,
        blockSize: Int,
        useVisionLanguageFactory: Bool,
        requiresSharedTargetKV: Bool,
        isStatefulMTP: Bool,
        mainContainer: ModelContainer
    ) async -> ResolvedSpeculativeDecoding? {
        do {
            let factory = useVisionLanguageFactory
                ? MTPDrafterModelFactory.visionLanguage
                : MTPDrafterModelFactory.shared
            let drafterContainer = try await withError {
                try await factory.loadContainer(
                    from: directory,
                    using: HuggingFaceTokenizerLoader())
            }
            // Extract drafter reference cleanly before entering mainContainer so
            // container locks are never nested.
            let drafterBox = await drafterContainer.perform { context in
                UncheckedBox(value: context.model)
            }
            let compatible = await mainContainer.perform { mainContext in
                (try? drafterBox.value.validateCompatibility(with: mainContext.model)) != nil
            }
            guard compatible else { return nil }

            let effectiveBlockSize = min(
                blockSize,
                drafterBox.value.maximumBlockSize ?? blockSize)
            let config = try SpeculativeDecodingConfig(
                mtpDrafter: drafterContainer,
                blockSize: effectiveBlockSize)
            let effectiveRequiresSharedKV =
                requiresSharedTargetKV || drafterBox.value.requiresSharedTargetKV
            let effectiveIsStateful =
                isStatefulMTP || (drafterBox.value is any StatefulMTPDrafterModel)
            return ResolvedSpeculativeDecoding(
                id: "\(idPrefix):\(effectiveBlockSize)",
                config: config,
                requiresSharedTargetKV: effectiveRequiresSharedKV,
                isStatefulMTP: effectiveIsStateful)
        } catch {
            return nil
        }
    }

    private static func isMTPTensorName(_ key: String) -> Bool {
        key.hasPrefix("mtp.") || key.hasPrefix("model.mtp.")
    }

    private static func safetensorsHeaderContainsMTP(at url: URL) -> Bool {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return false }
        defer { try? handle.close() }
        guard let lengthData = try? handle.read(upToCount: 8),
              lengthData.count == 8
        else { return false }

        var rawLength: UInt64 = 0
        withUnsafeMutableBytes(of: &rawLength) { destination in
            _ = lengthData.copyBytes(to: destination)
        }
        let headerLength = UInt64(littleEndian: rawLength)
        guard headerLength > 0, headerLength <= maxSafetensorsHeaderBytes else {
            return false
        }

        guard let headerData = try? handle.read(upToCount: Int(headerLength)),
              headerData.count == Int(headerLength),
              let headerObject = try? JSONSerialization.jsonObject(with: headerData)
                as? [String: Any]
        else { return false }

        return headerObject.keys.contains(where: isMTPTensorName)
    }
}
