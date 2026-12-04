import CoreImage
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXVLM

/// Shared contract for MLX models that stream expert weights directly from SSD.
protocol MLXSSDStreamableModel: AnyObject {
    var isStreamingExpertsActive: Bool { get }
    var streamingResidentSlotBytes: UInt64 { get }
    func releaseStreamingResources()
    func consumeStreamingError() -> Error?
}

/// One MLX model held in RAM, with a KV-cached ChatSession per conversation.
final class MLXEngine: ChatEngine, @unchecked Sendable {
    struct PriorMessageKey: Equatable, Sendable {
        let role: EngineMessage.Role
        let text: String
    }

    struct SessionConfigKey: Equatable, Sendable {
        let systemPrompt: String
        let kvCache: KVCacheConfiguration?
        let maxKVSize: Int?
        let prefillStepSize: Int?
        let speculativeID: String?
        let thinkingEnabled: Bool
        let thinkingEffort: ThinkingEffort?

        init(
            systemPrompt: String,
            kvCache: KVCacheConfiguration?,
            maxKVSize: Int?,
            prefillStepSize: Int?,
            speculativeID: String?,
            thinkingEnabled: Bool = true,
            thinkingEffort: ThinkingEffort? = nil
        ) {
            self.systemPrompt = systemPrompt
            self.kvCache = kvCache
            self.maxKVSize = maxKVSize
            self.prefillStepSize = prefillStepSize
            self.speculativeID = speculativeID
            self.thinkingEnabled = thinkingEnabled
            self.thinkingEffort = thinkingEffort
        }
    }

    enum SessionReuseAction: Equatable, Sendable {
        case reuseDirect
        case forkExisting
        case forkWarmPrefix
        case fresh
    }

    let model: CatalogModel
    private let streamingSettings: StreamedMoERuntimeSettings?
    private let explicitExpertCacheSlots: Int?
    var id: String { model.id }

    private let stateLock = NSLock()
    private var container: ModelContainer?
    private var loadedDirectory: URL?
    private var loadedCapabilities: CatalogModel?
    private var loadedWeightBytes: Int = 0
    private var loadedIsInkling2: Bool = false
    private var loadedIsQwen4MoE: Bool = false
    private var loadedSupportsTrimmableKV: Bool = false
    private var loadedSupportsTurboQuantKV: Bool = false
    private var wiredPolicy: WiredBudgetPolicy?
    private var reservationTicket: WiredMemoryTicket?
    private var hasResolvedSpeculativeWhenEnabled: Bool = false
    private var cachedSpeculativeWhenEnabled: ResolvedSpeculativeDecoding?
    private var inFlightSpeculativeResolve: Task<ResolvedSpeculativeDecoding?, Never>?
    private var streamingCleanup: (@Sendable () -> Void)?
    private var streamingErrorPoller: (@Sendable () -> Error?)?
    private var session: ChatSession?
    private var sessionConversationID: UUID?
    private var sessionSystemPrompt: String?
    /// Exact prior (non-pending) message signature the session has incorporated.
    /// Any mismatch (regenerate, delete, edit, cancel mid-stream) forces a rebuild.
    private var sessionKnownPriorSignature: [PriorMessageKey] = []
    private var sessionConfigKey: SessionConfigKey?
    private var sessionOwnedByToken: UInt64 = 0
    private var warmPrefixSession: ChatSession?
    private var warmPrefixConfigKey: SessionConfigKey?
    private var prewarmTask: Task<Void, Never>?
    private var prewarmSystemPrompt: String?
    private var prewarmTurboQuantEnabled: Bool = false
    private var prewarmSpeculativeEnabled: Bool = false
    private var prewarmThinkingEnabled: Bool = true
    private var prewarmThinkingEffort: ThinkingEffort = .high
    /// Deduplicates concurrent load requests (switch-warming + first send) so the
    /// multi-GB weights are never materialized twice.
    private var inFlightLoad: Task<Void, Error>?
    /// Monotonic generation bumped on `unload()` so a racing load cannot
    /// resurrect a container after unload.
    private var loadGeneration: UInt64 = 0
    /// Serializes overlapping `stream()` turns on the shared `ChatSession`.
    private var activeStreamTask: Task<Void, Never>?
    private var activeStreamToken: UInt64 = 0

    init(
        model: CatalogModel,
        streamingSettings: StreamedMoERuntimeSettings? = nil,
        expertCacheSlots: Int? = nil
    ) {
        self.model = model
        self.streamingSettings = streamingSettings
        self.explicitExpertCacheSlots = expertCacheSlots
    }

    var isLoaded: Bool { stateLock.withLock { container != nil } }

    var currentLoadGeneration: UInt64 { stateLock.withLock { loadGeneration } }

    var hasWarmPrefixSession: Bool { stateLock.withLock { warmPrefixSession != nil } }

    func waitForPrewarmForTesting() async {
        let task = stateLock.withLock { prewarmTask }
        await task?.value
    }

    func isLoadGenerationCurrent(_ generation: UInt64) -> Bool {
        stateLock.withLock { loadGeneration == generation }
    }

    nonisolated static func shouldRebuildSession(
        hasSession: Bool,
        sessionConversationID: UUID?,
        sessionSystemPrompt: String?,
        sessionKnownPriorSignature: [PriorMessageKey],
        conversationID: UUID,
        systemPrompt: String,
        prior: [EngineMessage]
    ) -> Bool {
        guard hasSession,
              sessionConversationID == conversationID,
              sessionSystemPrompt == systemPrompt
        else { return true }
        let priorSignature = prior.map { PriorMessageKey(role: $0.role, text: $0.text) }
        return sessionKnownPriorSignature != priorSignature
    }

    nonisolated static func sessionReuseAction(
        needsRebuild: Bool,
        activeConfigMatches: Bool,
        warmPrefixConfigMatches: Bool,
        sameConversation: Bool,
        hasPrior: Bool,
        usesStatefulMTP: Bool,
        supportsTrimmableKV: Bool = true
    ) -> SessionReuseAction {
        if !needsRebuild && activeConfigMatches {
            return .reuseDirect
        }
        if usesStatefulMTP || !supportsTrimmableKV {
            return .fresh
        }
        if activeConfigMatches && sameConversation && hasPrior {
            return .forkExisting
        }
        if warmPrefixConfigMatches {
            return .forkWarmPrefix
        }
        if activeConfigMatches {
            return .forkExisting
        }
        return .fresh
    }

    nonisolated static func turboQuantKVCacheConfiguration(
        enabled: Bool,
        isInkling2: Bool,
        isQwen4MoE: Bool = false,
        requiresSharedTargetKV: Bool,
        maxContextTokens: Int?
    ) -> KVCacheConfiguration? {
        guard enabled, !isInkling2, !requiresSharedTargetKV else { return nil }
        guard let turbo = try? TurboQuantKVCacheConfiguration(
            keyPrecision: .affineEightBit,
            valuePrecision: .threeBit,
            compressionStart: 512)
        else { return nil }
        let capacity: KVCacheConfiguration.Capacity?
        if !isQwen4MoE, let maxContextTokens, maxContextTokens > 0 {
            let preserved = min(4, max(0, maxContextTokens - 1))
            capacity = try? KVCacheConfiguration.Capacity(
                maxTokens: maxContextTokens,
                preservedPrefixTokens: preserved)
        } else {
            capacity = nil
        }
        return KVCacheConfiguration(
            capacity: capacity,
            strategy: .turboQuant(turbo),
            compatibility: .allowPartial)
    }

    nonisolated static func turboQuantStatusDescription(
        for model: CatalogModel?,
        enabled: Bool,
        speculativeEnabled: Bool = false,
        isAppleIntelligence: Bool = false,
        directoryLookup: (String) -> URL? = { ModelStore.localMLXModelDirectory(for: $0) }
    ) -> String {
        if isAppleIntelligence {
            return "Not used by Apple Intelligence."
        }
        guard let model else {
            return "Applies to local MLX models on chats over 512 tokens."
        }
        if model.backend == .streamedMoE {
            return "Not used by \(model.displayName) (.gturbo SSD backend uses fixed FP16 KV)."
        }
        if ModelCatalog.isInkling2Family(model.huggingFaceRepoID) {
            return "Not used by \(model.displayName) (looped sliding KV cache)."
        }
        if !enabled {
            return "Off for \(model.pickerDisplayName)."
        }
        if SpeculativeDecodingResolver.activeRequiresSharedTargetKV(
            for: model,
            enabled: speculativeEnabled,
            directoryLookup: directoryLookup)
        {
            return "Paused for \(model.pickerDisplayName) while Speculative Decoding shares the target KV cache."
        }
        return "Active for \(model.pickerDisplayName) on chats over 512 tokens."
    }

    nonisolated static func buildGenerateParameters(
        temperature: Double,
        streamingSettings: StreamedMoERuntimeSettings?,
        kvCache: KVCacheConfiguration?,
        isInkling2: Bool = false,
        isQwen4MoE: Bool = false,
        thinkingEffort: ThinkingEffort? = nil
    ) -> GenerateParameters {
        var params = GenerateParameters(temperature: Float(temperature))
        // Safety cap: bound runaway generation. Small quantized reasoning
        // models (e.g. Gemma 4 12B 4-bit) can loop in their thinking phase
        // for thousands of tokens without closing it. Normal replies are far
        // shorter, so this only stops a true runaway from generating forever.
        let turnMaxTokens = isInkling2
            ? (thinkingEffort?.maxGenerationTokens ?? ThinkingEffort.high.maxGenerationTokens)
            : 8192
        params.maxTokens = turnMaxTokens
        if let kvCache {
            params.kvCache = kvCache
            params.maxKVSize = nil
        } else if let streamingSettings, !isQwen4MoE {
            params.maxKVSize = isInkling2
                ? max(streamingSettings.contextTokens, turnMaxTokens + 2_048)
                : streamingSettings.contextTokens
        }
        if streamingSettings != nil {
            params.prefill = PrefillParameters(
                stepSize: Inkling2StreamingConfig.defaultPrefillChunkSize)
        }
        return params
    }

    nonisolated static func wiredBudgetPolicy(
        weightBytes: Int,
        residentSlotBytes: UInt64
    ) -> WiredBudgetPolicy {
        let clampedWeights = max(0, weightBytes)
        let clampedSlots = Int(min(residentSlotBytes, UInt64(Int.max)))
        let (rawBase, overflow) = clampedWeights.addingReportingOverflow(clampedSlots)
        let totalBase = overflow ? Int.max : rawBase
        if let maxWorkingSet = GPU.maxRecommendedWorkingSetBytes(), maxWorkingSet > 0 {
            // Keep baseBytes within the Metal working-set cap so ticket admission
            // never suspends indefinitely when a model approaches device memory.
            return WiredBudgetPolicy(
                baseBytes: min(totalBase, maxWorkingSet),
                cap: maxWorkingSet)
        }
        return WiredBudgetPolicy(baseBytes: totalBase)
    }

    nonisolated static func activeWiredWorkspaceBytes(
        for policy: WiredBudgetPolicy,
        preferredBytes: Int = 256 * 1024 * 1024
    ) -> Int {
        guard let cap = policy.cap else { return max(0, preferredBytes) }
        let headroom = max(0, cap - policy.baseBytes)
        return min(max(0, preferredBytes), headroom)
    }

    nonisolated static func isTurboQuantKVEnabled() -> Bool {
        UserDefaults.standard.object(forKey: Keys.turboQuantKVEnabled) as? Bool
            ?? Keys.Defaults.turboQuantKVEnabled
    }

    nonisolated static func isSpeculativeDecodingEnabled() -> Bool {
        UserDefaults.standard.object(forKey: Keys.speculativeDecodingEnabled) as? Bool
            ?? Keys.Defaults.speculativeDecodingEnabled
    }

    func load(progress: @escaping @Sendable (Double) -> Void) async throws {
        enum Action {
            case alreadyLoaded
            case join(Task<Void, Error>)
            case start(Task<Void, Error>, UInt64)
        }
        let action: Action = stateLock.withLock {
            if container != nil { return .alreadyLoaded }
            if let existing = inFlightLoad { return .join(existing) }
            let generation = loadGeneration
            let task = Task { try await self.performLoad(generation: generation, progress: progress) }
            inFlightLoad = task
            return .start(task, generation)
        }
        switch action {
        case .alreadyLoaded:
            return
        case .join(let existing):
            try await existing.value
        case .start(let task, let generation):
            defer {
                stateLock.withLock {
                    if loadGeneration == generation {
                        inFlightLoad = nil
                    }
                }
            }
            try await task.value
        }
    }

    /// Buffer-cache limit while a model is loaded and generating: 2% of physical
    /// RAM, floored at 64 MB and capped at 512 MB so MLX reuses Metal buffers
    /// across decode steps without holding excessive memory.
    nonisolated static func activeBufferCacheLimit(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        let floorBytes = 64 * 1024 * 1024
        let capBytes = 512 * 1024 * 1024
        let scaled = Int(min(physicalMemoryBytes / 50, UInt64(capBytes)))
        return max(floorBytes, min(scaled, capBytes))
    }

    nonisolated static func effectiveBufferCacheLimit(
        streaming: Bool,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        let standard = activeBufferCacheLimit(physicalMemoryBytes: physicalMemoryBytes)
        return streaming ? min(64 * 1024 * 1024, standard) : standard
    }

    private func performLoad(
        generation: UInt64,
        progress: @escaping @Sendable (Double) -> Void
    ) async throws {
        // Local-first: a complete on-disk copy (plain ~/Models/<org>/<name> layout or a
        // hub snapshot) loads offline. A `.directory` configuration resolves without the
        // downloader AND keeps extraEOSTokens — the bare `loadContainer(from: URL, …)`
        // overload would drop them and Qwen models would run past <|im_end|>.
        guard let localDirectory = ModelStore.localMLXModelDirectory(for: model.huggingFaceRepoID) else {
            throw EngineError.unavailable(
                "This model is not downloaded or its files are missing.")
        }
        do {
            try ModelWeightNormalizer.normalizeIfNeeded(in: localDirectory)
        } catch {
            throw EngineError.generationFailed(
                "Couldn't prepare the model weights: \(error.localizedDescription)")
        }
        let configData = try? Data(contentsOf: localDirectory.appendingPathComponent("config.json"))
        let capabilities = ModelCatalog.applyingKnownCapabilities(to: model, configJSON: configData)
        let configuration = ModelConfiguration(
            directory: localDirectory, extraEOSTokens: capabilities.extraEOSTokens)
        await LFM3.register()
        await Spark25.register()
        await Inkling2.register()
        await Qwen4MoE.register()
        await SpeculativeDecodingResolver.registerDrafters()

        let variant = MLXStreamedInstall.variant(forStreamedModelID: model.id)
        let usesSSDStreaming =
            streamingSettings != nil
            || model.backend == .mlxStreamed
            || explicitExpertCacheSlots != nil
        let expertCacheSlots = explicitExpertCacheSlots
            ?? MLXStreamedInstall.currentExpertCacheSlots(for: variant)
        let inklingStreamingConfig: Inkling2StreamingConfig? = usesSSDStreaming
            ? Inkling2StreamingConfig(
                modelDirectory: localDirectory,
                expertCacheSlots: expertCacheSlots)
            : nil
        let qwen4StreamingConfig: Qwen4MoEStreamingConfig? = usesSSDStreaming
            ? Qwen4MoEStreamingConfig(
                modelDirectory: localDirectory,
                expertCacheSlots: expertCacheSlots)
            : nil
        Memory.cacheLimit = Self.effectiveBufferCacheLimit(streaming: usesSSDStreaming)
        let loadProgress = LoadProgressHandlers.weights { weightProgress in
            progress(weightProgress.fractionCompleted)
        }

        do {
            // Route mlx C-level errors (e.g. affine quantize rejection) into
            // thrown MLXError.caught instead of the default fatalError/SIGTRAP.
            // Vision models and all Qwen4 checkpoints load via VLMModelFactory
            // (Qwen4 uses Qwen4MoEProcessor to bypass swift-jinja's `call` bug).
            let useVLMFactory =
                capabilities.supportsVision
                || model.supportsVision
                || Qwen4MoE.isQwen4Config(configData)
            let loaded = try await Inkling2.withStreamingLoad(inklingStreamingConfig) {
                try await Qwen4MoE.withStreamingLoad(qwen4StreamingConfig) {
                    try await withError {
                        if useVLMFactory {
                            try await VLMModelFactory.shared.loadContainer(
                                from: HubDownloader(ModelStore.hubClient),
                                using: HuggingFaceTokenizerLoader(),
                                configuration: configuration,
                                progress: loadProgress)
                        } else {
                            try await LLMModelFactory.shared.loadContainer(
                                from: HubDownloader(ModelStore.hubClient),
                                using: HuggingFaceTokenizerLoader(),
                                configuration: configuration,
                                progress: loadProgress)
                        }
                    }
                }
            }
            if usesSSDStreaming {
                let active = await loaded.perform { context in
                    (context.model as? any MLXSSDStreamableModel)?.isStreamingExpertsActive == true
                }
                guard active else {
                    await loaded.perform { context in
                        (context.model as? any MLXSSDStreamableModel)?.releaseStreamingResources()
                    }
                    throw EngineError.generationFailed(
                        "SSD-streamed expert loader did not activate for \(model.displayName).")
                }
            }
            let currentStreamingSettings = streamingSettings
            let inspection = await loaded.perform { context -> (
                cleanup: (@Sendable () -> Void)?,
                errorPoller: (@Sendable () -> Error?)?,
                weightBytes: Int,
                streamingSlotBytes: UInt64,
                isInkling2: Bool,
                isQwen4MoE: Bool,
                supportsTrimmableKV: Bool,
                supportsTurboQuantKV: Bool
            ) in
                let isInkling2 = context.model is Inkling2
                let isQwen4MoE = context.model is Qwen4MoEModel
                let weightBytes = context.model.parameters().flattened().reduce(0) {
                    $0 + $1.1.nbytes
                }
                let streamingSlotBytes: UInt64 =
                    (context.model as? any MLXSSDStreamableModel)?.streamingResidentSlotBytes ?? 0

                let supportsTrimmableKV: Bool
                if let probeCache = try? context.model.newCache(parameters: nil),
                   !probeCache.isEmpty
                {
                    supportsTrimmableKV = canTrimPromptCache(probeCache)
                } else {
                    supportsTrimmableKV = false
                }

                let supportsTurboQuantKV: Bool
                if !isInkling2,
                   let turboConfig = Self.turboQuantKVCacheConfiguration(
                       enabled: true,
                       isInkling2: false,
                       isQwen4MoE: isQwen4MoE,
                       requiresSharedTargetKV: false,
                       maxContextTokens: currentStreamingSettings?.contextTokens)
                {
                    let probeParams = Self.buildGenerateParameters(
                        temperature: 0,
                        streamingSettings: currentStreamingSettings,
                        kvCache: turboConfig,
                        isQwen4MoE: isQwen4MoE)
                    if let status = try? context.model.cacheStatus(parameters: probeParams) {
                        supportsTurboQuantKV =
                            status.compressedLayerCount > 0 || status.pendingLayerCount > 0
                    } else {
                        supportsTurboQuantKV = false
                    }
                } else {
                    supportsTurboQuantKV = false
                }

                let cleanup: (@Sendable () -> Void)?
                let poller: (@Sendable () -> Error?)?
                if let streamable = context.model as? any MLXSSDStreamableModel {
                    cleanup = { [weak streamable] in
                        streamable?.releaseStreamingResources()
                    }
                    poller = { [weak streamable] in
                        streamable?.consumeStreamingError()
                    }
                } else {
                    cleanup = nil
                    poller = nil
                }
                return (
                    cleanup,
                    poller,
                    weightBytes,
                    streamingSlotBytes,
                    isInkling2,
                    isQwen4MoE,
                    supportsTrimmableKV,
                    supportsTurboQuantKV
                )
            }
            let policy = Self.wiredBudgetPolicy(
                weightBytes: inspection.weightBytes,
                residentSlotBytes: inspection.streamingSlotBytes)
            let reservation = WiredMemoryTicket(size: 0, policy: policy, kind: .reservation)

            // Unloaded (model switch) while we were loading: drop the weights
            // instead of resurrecting a container nobody owns.
            try Task.checkCancellation()
            let committed = stateLock.withLock { () -> Bool in
                guard loadGeneration == generation else { return false }
                container = loaded
                loadedDirectory = localDirectory
                loadedCapabilities = capabilities
                loadedWeightBytes = inspection.weightBytes
                loadedIsInkling2 = inspection.isInkling2
                loadedIsQwen4MoE = inspection.isQwen4MoE
                loadedSupportsTrimmableKV = inspection.supportsTrimmableKV
                loadedSupportsTurboQuantKV = inspection.supportsTurboQuantKV
                wiredPolicy = policy
                reservationTicket = reservation
                hasResolvedSpeculativeWhenEnabled = false
                cachedSpeculativeWhenEnabled = nil
                inFlightSpeculativeResolve = nil
                session = nil
                sessionConversationID = nil
                sessionSystemPrompt = nil
                sessionKnownPriorSignature = []
                sessionConfigKey = nil
                sessionOwnedByToken = 0
                warmPrefixSession = nil
                warmPrefixConfigKey = nil
                prewarmTask = nil
                prewarmSystemPrompt = nil
                streamingCleanup = inspection.cleanup
                streamingErrorPoller = inspection.errorPoller
                return true
            }
            guard committed else {
                inspection.cleanup?()
                throw CancellationError()
            }

            _ = await reservation.start()
            guard isLoadGenerationCurrent(generation) else {
                _ = await reservation.end()
                throw CancellationError()
            }

            if !usesSSDStreaming, inspection.supportsTrimmableKV {
                startBackgroundPrewarm(
                    generation: generation,
                    container: loaded,
                    capabilities: capabilities,
                    localDirectory: localDirectory,
                    weightBytes: inspection.weightBytes,
                    isInkling2: inspection.isInkling2,
                    isQwen4MoE: inspection.isQwen4MoE,
                    supportsTurboQuantKV: inspection.supportsTurboQuantKV,
                    wiredPolicy: policy)
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            throw Self.mapLoadError(error)
        }
    }

    func unload() {
        let (loadToCancel, streamToCancel, prewarmToCancel, speculativeToCancel, cleanup, reservationToEnd) =
            stateLock.withLock {
                () -> (
                    Task<Void, Error>?,
                    Task<Void, Never>?,
                    Task<Void, Never>?,
                    Task<ResolvedSpeculativeDecoding?, Never>?,
                    (@Sendable () -> Void)?,
                    WiredMemoryTicket?
                ) in
                loadGeneration &+= 1
                activeStreamToken &+= 1
                let loadTask = inFlightLoad
                let streamTask = activeStreamTask
                let warmTask = prewarmTask
                let specTask = inFlightSpeculativeResolve
                let releaseHook = streamingCleanup
                let ticket = reservationTicket
                inFlightLoad = nil
                activeStreamTask = nil
                prewarmTask = nil
                prewarmSystemPrompt = nil
                inFlightSpeculativeResolve = nil
                hasResolvedSpeculativeWhenEnabled = false
                cachedSpeculativeWhenEnabled = nil
                streamingCleanup = nil
                streamingErrorPoller = nil
                reservationTicket = nil
                wiredPolicy = nil
                session = nil
                sessionConversationID = nil
                sessionSystemPrompt = nil
                sessionKnownPriorSignature = []
                sessionConfigKey = nil
                sessionOwnedByToken = 0
                warmPrefixSession = nil
                warmPrefixConfigKey = nil
                container = nil
                loadedDirectory = nil
                loadedCapabilities = nil
                loadedWeightBytes = 0
                loadedIsInkling2 = false
                loadedIsQwen4MoE = false
                loadedSupportsTrimmableKV = false
                loadedSupportsTurboQuantKV = false
                return (loadTask, streamTask, warmTask, specTask, releaseHook, ticket)
            }
        loadToCancel?.cancel()
        streamToCancel?.cancel()
        prewarmToCancel?.cancel()
        speculativeToCancel?.cancel()
        if let reservationToEnd {
            Task { _ = await reservationToEnd.end() }
        }
        cleanup?()
        Memory.cacheLimit = 0
        Memory.clearCache()
    }

    private func resolveSpeculativeDecoding(
        generation: UInt64,
        container: ModelContainer,
        capabilities: CatalogModel,
        localDirectory: URL,
        weightBytes: Int,
        enabled: Bool
    ) async -> ResolvedSpeculativeDecoding? {
        guard enabled else { return nil }

        enum Action {
            case stale
            case cached(ResolvedSpeculativeDecoding?)
            case join(Task<ResolvedSpeculativeDecoding?, Never>)
            case start(Task<ResolvedSpeculativeDecoding?, Never>)
        }

        let action: Action = stateLock.withLock {
            guard loadGeneration == generation else { return .stale }
            if hasResolvedSpeculativeWhenEnabled {
                return .cached(cachedSpeculativeWhenEnabled)
            }
            if let existing = inFlightSpeculativeResolve {
                return .join(existing)
            }
            let task = Task<ResolvedSpeculativeDecoding?, Never> { [self] in
                let resolved = await SpeculativeDecodingResolver.resolve(
                    for: capabilities,
                    localDirectory: localDirectory,
                    mainContainer: container,
                    mainWeightBytes: weightBytes,
                    enabled: true)
                stateLock.withLock {
                    guard loadGeneration == generation else { return }
                    if !Task.isCancelled {
                        hasResolvedSpeculativeWhenEnabled = true
                        cachedSpeculativeWhenEnabled = resolved
                    }
                    inFlightSpeculativeResolve = nil
                }
                return resolved
            }
            inFlightSpeculativeResolve = task
            return .start(task)
        }

        switch action {
        case .stale:
            return nil
        case .cached(let resolved):
            return resolved
        case .join(let task), .start(let task):
            return await task.value
        }
    }

    private func startBackgroundPrewarm(
        generation: UInt64,
        container: ModelContainer,
        capabilities: CatalogModel,
        localDirectory: URL,
        weightBytes: Int,
        isInkling2: Bool,
        isQwen4MoE: Bool,
        supportsTurboQuantKV: Bool,
        wiredPolicy: WiredBudgetPolicy
    ) {
        let systemPrompt = PromptBuilder.currentSystemPrompt()
        let turboQuantEnabled = Self.isTurboQuantKVEnabled()
        let speculativeEnabled = Self.isSpeculativeDecodingEnabled()
        let thinkingEnabled = ThinkingPreference.isEnabled
        let thinkingEffort = ThinkingPreference.effort

        let task = Task(priority: .utility) { [self] in
            defer {
                stateLock.withLock {
                    if loadGeneration == generation {
                        prewarmTask = nil
                    }
                }
            }
            guard !Task.isCancelled, isLoadGenerationCurrent(generation) else { return }
            let resolvedSpeculative = await resolveSpeculativeDecoding(
                generation: generation,
                container: container,
                capabilities: capabilities,
                localDirectory: localDirectory,
                weightBytes: weightBytes,
                enabled: speculativeEnabled)
            guard !Task.isCancelled, isLoadGenerationCurrent(generation) else { return }
            // Stateful MTP drafters drop speculation when rewound; skip prewarm
            // so the first real turn starts cold with stateful MTP active.
            if resolvedSpeculative?.isStatefulMTP == true {
                return
            }

            let kvCache = Self.turboQuantKVCacheConfiguration(
                enabled: turboQuantEnabled && supportsTurboQuantKV,
                isInkling2: isInkling2,
                isQwen4MoE: isQwen4MoE,
                requiresSharedTargetKV: resolvedSpeculative?.requiresSharedTargetKV == true,
                maxContextTokens: streamingSettings?.contextTokens)
            var params = Self.buildGenerateParameters(
                temperature: 0,
                streamingSettings: streamingSettings,
                kvCache: kvCache,
                isInkling2: isInkling2,
                isQwen4MoE: isQwen4MoE,
                thinkingEffort: isInkling2 ? thinkingEffort : nil)
            params.maxTokens = 1

            let configKey = SessionConfigKey(
                systemPrompt: systemPrompt,
                kvCache: kvCache,
                maxKVSize: params.maxKVSize,
                prefillStepSize: params.prefill.stepSize,
                speculativeID: resolvedSpeculative?.id,
                thinkingEnabled: thinkingEnabled,
                thinkingEffort: isInkling2 ? thinkingEffort : nil)

            let templateSession = ChatSession(
                container,
                instructions: systemPrompt,
                speculativeDecoding: resolvedSpeculative?.config,
                generateParameters: params)
            templateSession.additionalContext = Self.additionalContext(
                isInkling2: isInkling2,
                thinking: capabilities.thinking,
                thinkingEnabled: thinkingEnabled,
                thinkingEffort: thinkingEffort)

            do {
                try await withActiveWiredLimit(policy: wiredPolicy) {
                    for try await _ in templateSession.streamDetails(to: " ") {
                        try Task.checkCancellation()
                    }
                }
            } catch {
                return
            }

            guard !Task.isCancelled else { return }
            stateLock.withLock {
                guard loadGeneration == generation else { return }
                warmPrefixSession = templateSession
                warmPrefixConfigKey = configKey
            }
        }

        let installed = stateLock.withLock { () -> Bool in
            guard loadGeneration == generation else { return false }
            prewarmTask = task
            prewarmSystemPrompt = systemPrompt
            prewarmTurboQuantEnabled = turboQuantEnabled
            prewarmSpeculativeEnabled = speculativeEnabled
            prewarmThinkingEnabled = thinkingEnabled
            prewarmThinkingEffort = thinkingEffort
            return true
        }
        if !installed {
            task.cancel()
        }
    }

    private func withActiveWiredLimit<R>(
        policy: WiredBudgetPolicy?,
        _ body: () async throws -> R
    ) async rethrows -> R {
        guard let policy else {
            return try await body()
        }
        let activeTicket = WiredMemoryTicket(
            size: Self.activeWiredWorkspaceBytes(for: policy),
            policy: policy,
            kind: .active)
        return try await activeTicket.withWiredLimit {
            try await body()
        }
    }

    private static func mapLoadError(_ error: Error) -> Error {
        let text = String(describing: error)
        if text.contains("[quantize]") || text.localizedCaseInsensitiveContains("not supported") {
            return EngineError.generationFailed(
                "This model's quantization isn't supported by the MLX runtime in this build.")
        }
        if text.localizedCaseInsensitiveContains("unsupported") || text.localizedCaseInsensitiveContains("model type") {
            return EngineError.generationFailed("This model's architecture isn't supported by the MLX runtime.")
        }
        return EngineError.generationFailed("Couldn't load the model: \(error.localizedDescription)")
    }

    private func resetSessionIfOwned(by streamToken: UInt64) {
        stateLock.withLock {
            guard sessionOwnedByToken == streamToken || activeStreamToken == streamToken else {
                return
            }
            session = nil
            sessionConfigKey = nil
            sessionKnownPriorSignature = []
            sessionOwnedByToken = 0
        }
    }

    func stream(
        history: [EngineMessage],
        systemPrompt: String,
        temperature: Double,
        conversationID: UUID
    ) -> AsyncThrowingStream<EngineEvent, Error> {
        AsyncThrowingStream { continuation in
            let (streamToken, previousTask): (UInt64, Task<Void, Never>?) = stateLock.withLock {
                activeStreamToken &+= 1
                let prior = activeStreamTask
                return (activeStreamToken, prior)
            }
            previousTask?.cancel()

            let task = Task { [self] in
                if let previousTask {
                    await previousTask.value
                }
                defer {
                    stateLock.withLock {
                        if activeStreamToken == streamToken {
                            activeStreamTask = nil
                        }
                    }
                }

                var eventRouter: ThinkingEventRouter?
                var inklingSanitizer = InklingFrameSanitizer()
                var emittedAssistantText = ""
                do {
                    try Task.checkCancellation()
                    let snapshot = stateLock.withLock {
                        (
                            isCurrent: activeStreamToken == streamToken,
                            generation: loadGeneration,
                            container: container,
                            loadedDirectory: loadedDirectory,
                            capabilities: loadedCapabilities,
                            weightBytes: loadedWeightBytes,
                            isInkling2: loadedIsInkling2,
                            isQwen4MoE: loadedIsQwen4MoE,
                            supportsTrimmableKV: loadedSupportsTrimmableKV,
                            supportsTurboQuantKV: loadedSupportsTurboQuantKV,
                            wiredPolicy: wiredPolicy,
                            prewarmTask: prewarmTask,
                            prewarmSystemPrompt: prewarmSystemPrompt,
                            prewarmTurboQuantEnabled: prewarmTurboQuantEnabled,
                            prewarmSpeculativeEnabled: prewarmSpeculativeEnabled,
                            prewarmThinkingEnabled: prewarmThinkingEnabled,
                            prewarmThinkingEffort: prewarmThinkingEffort,
                            streamingErrorPoller: streamingErrorPoller
                        )
                    }
                    guard snapshot.isCurrent else { throw CancellationError() }
                    guard let container = snapshot.container else {
                        throw EngineError.generationFailed("Model is not loaded.")
                    }

                    let turboQuantEnabled = Self.isTurboQuantKVEnabled()
                    let speculativeEnabled = Self.isSpeculativeDecodingEnabled()
                    let thinkingEnabled = ThinkingPreference.isEnabled
                    let thinkingEffort = ThinkingPreference.effort

                    if let pendingPrewarm = snapshot.prewarmTask {
                        let prewarmMatches =
                            snapshot.prewarmSystemPrompt == systemPrompt
                            && snapshot.prewarmTurboQuantEnabled == turboQuantEnabled
                            && snapshot.prewarmSpeculativeEnabled == speculativeEnabled
                            && snapshot.prewarmThinkingEnabled == thinkingEnabled
                            && (!snapshot.isInkling2 || snapshot.prewarmThinkingEffort == thinkingEffort)
                        if !prewarmMatches {
                            pendingPrewarm.cancel()
                        }
                        await withTaskCancellationHandler {
                            await pendingPrewarm.value
                        } onCancel: {
                            pendingPrewarm.cancel()
                        }
                        try Task.checkCancellation()
                    }

                    let effectiveModel = snapshot.capabilities
                        ?? ModelCatalog.applyingKnownCapabilities(to: model)
                    let trimmed = PromptBuilder.trimmed(
                        history: history, ctxTokens: effectiveModel.runtimeContextTokens)
                    guard let pending = trimmed.last, pending.role == .user else {
                        throw EngineError.generationFailed("No pending user message.")
                    }
                    let prior = Array(trimmed.dropLast())
                    let priorSignature = prior.map { PriorMessageKey(role: $0.role, text: $0.text) }

                    let resolvedSpeculative: ResolvedSpeculativeDecoding?
                    if let localDirectory = snapshot.loadedDirectory {
                        resolvedSpeculative = await resolveSpeculativeDecoding(
                            generation: snapshot.generation,
                            container: container,
                            capabilities: effectiveModel,
                            localDirectory: localDirectory,
                            weightBytes: snapshot.weightBytes,
                            enabled: speculativeEnabled)
                    } else {
                        resolvedSpeculative = nil
                    }
                    try Task.checkCancellation()

                    let kvCache = Self.turboQuantKVCacheConfiguration(
                        enabled: turboQuantEnabled && snapshot.supportsTurboQuantKV,
                        isInkling2: snapshot.isInkling2,
                        isQwen4MoE: snapshot.isQwen4MoE,
                        requiresSharedTargetKV: resolvedSpeculative?.requiresSharedTargetKV == true,
                        maxContextTokens: streamingSettings?.contextTokens)
                    let params = Self.buildGenerateParameters(
                        temperature: temperature,
                        streamingSettings: streamingSettings,
                        kvCache: kvCache,
                        isInkling2: snapshot.isInkling2,
                        isQwen4MoE: snapshot.isQwen4MoE,
                        thinkingEffort: snapshot.isInkling2 ? thinkingEffort : nil)
                    let configKey = SessionConfigKey(
                        systemPrompt: systemPrompt,
                        kvCache: kvCache,
                        maxKVSize: params.maxKVSize,
                        prefillStepSize: params.prefill.stepSize,
                        speculativeID: resolvedSpeculative?.id,
                        thinkingEnabled: thinkingEnabled,
                        thinkingEffort: snapshot.isInkling2 ? thinkingEffort : nil)

                    let sessionSnapshot = stateLock.withLock {
                        (
                            isCurrent: activeStreamToken == streamToken
                                && loadGeneration == snapshot.generation,
                            session: session,
                            conversationID: sessionConversationID,
                            systemPrompt: sessionSystemPrompt,
                            priorSignature: sessionKnownPriorSignature,
                            configKey: sessionConfigKey,
                            warmPrefixSession: warmPrefixSession,
                            warmPrefixConfigKey: warmPrefixConfigKey
                        )
                    }
                    guard sessionSnapshot.isCurrent else { throw CancellationError() }

                    let needsRebuild = Self.shouldRebuildSession(
                        hasSession: sessionSnapshot.session != nil,
                        sessionConversationID: sessionSnapshot.conversationID,
                        sessionSystemPrompt: sessionSnapshot.systemPrompt,
                        sessionKnownPriorSignature: sessionSnapshot.priorSignature,
                        conversationID: conversationID,
                        systemPrompt: systemPrompt,
                        prior: prior)

                    let reuseAction = Self.sessionReuseAction(
                        needsRebuild: needsRebuild,
                        activeConfigMatches: sessionSnapshot.session != nil
                            && sessionSnapshot.configKey == configKey,
                        warmPrefixConfigMatches: sessionSnapshot.warmPrefixSession != nil
                            && sessionSnapshot.warmPrefixConfigKey == configKey,
                        sameConversation: sessionSnapshot.conversationID == conversationID,
                        hasPrior: !prior.isEmpty,
                        usesStatefulMTP: resolvedSpeculative?.isStatefulMTP == true,
                        supportsTrimmableKV: snapshot.supportsTrimmableKV)

                    let priorMessages = prior.map {
                        Chat.Message(role: $0.role == .user ? .user : .assistant, content: $0.text)
                    }

                    func makeFreshSession() -> ChatSession {
                        ChatSession(
                            container,
                            instructions: systemPrompt,
                            history: priorMessages,
                            speculativeDecoding: resolvedSpeculative?.config,
                            generateParameters: params)
                    }

                    let activeSession: ChatSession
                    switch reuseAction {
                    case .reuseDirect:
                        guard let existing = sessionSnapshot.session else {
                            throw EngineError.generationFailed("Chat session unavailable.")
                        }
                        existing.generateParameters = params
                        activeSession = existing
                    case .forkExisting:
                        if let existing = sessionSnapshot.session {
                            let forked = await existing.fork(history: priorMessages)
                            forked.generateParameters = params
                            activeSession = forked
                        } else {
                            activeSession = makeFreshSession()
                        }
                    case .forkWarmPrefix:
                        if let warm = sessionSnapshot.warmPrefixSession {
                            let forked = await warm.fork(history: priorMessages)
                            forked.generateParameters = params
                            activeSession = forked
                        } else {
                            activeSession = makeFreshSession()
                        }
                    case .fresh:
                        activeSession = makeFreshSession()
                    }

                    let installedSession = stateLock.withLock { () -> Bool in
                        guard activeStreamToken == streamToken,
                              loadGeneration == snapshot.generation
                        else { return false }
                        if reuseAction != .reuseDirect {
                            session = activeSession
                            sessionConversationID = conversationID
                            sessionSystemPrompt = systemPrompt
                            sessionKnownPriorSignature = priorSignature
                            sessionConfigKey = configKey
                        }
                        sessionOwnedByToken = streamToken
                        return true
                    }
                    guard installedSession else { throw CancellationError() }

                    Memory.cacheLimit = Self.effectiveBufferCacheLimit(
                        streaming: streamingSettings != nil)
                    let isInkling2 = snapshot.isInkling2
                    let modelTraits = await container.perform { context in
                        let reasoningConfig = context.configuration.reasoningConfig
                        let components = Self.thinkingBudgetComponents(
                            isInkling2: isInkling2,
                            reasoningConfig: reasoningConfig,
                            tokenizer: context.tokenizer,
                            effort: thinkingEffort)
                        return (
                            runtimeSplitsReasoning: reasoningConfig != nil,
                            components: components
                        )
                    }
                    activeSession.components = modelTraits.components

                    // Reasoning routing: Inkling 2 takes `reasoning_effort` (low/medium/high)
                    // plus a hard thinking-token budget; Qwen3 / Ternary Bonsai / Gemma 4 take
                    // `enable_thinking`. When mlx-swift-lm already splits reasoning via
                    // `reasoningConfig`, `.reasoning` events pass straight through as
                    // `.thinkingDelta` and `.chunk` is not re-filtered.
                    let thinking = effectiveModel.thinking
                    activeSession.additionalContext = Self.additionalContext(
                        isInkling2: isInkling2,
                        thinking: thinking,
                        thinkingEnabled: thinkingEnabled,
                        thinkingEffort: thinkingEffort)

                    if !isInkling2, !modelTraits.runtimeSplitsReasoning {
                        var filter = ThinkTagFilter()
                        if let thinking {
                            let active = !thinking.toggleable || thinkingEnabled
                            // With thinking off the template pre-closes the span, so the stream
                            // is a plain answer — passthrough (the default filter) is correct.
                            filter = thinking.makeFilter(enabled: active)
                        }
                        eventRouter = ThinkingEventRouter(filter: filter)
                    }
                    var tokensPerSecond: Double?

                    let emitEvent: (EngineEvent) -> Void = { event in
                        if case .delta(let text) = event {
                            emittedAssistantText += text
                        }
                        _ = continuation.yield(event)
                    }

                    try await withActiveWiredLimit(policy: snapshot.wiredPolicy) {
                        // Images go only with the pending user turn; prior history
                        // stays text-only (old images are not re-fed to the KV cache).
                        let stream: AsyncThrowingStream<Generation, Error>
                        if effectiveModel.supportsVision, !pending.images.isEmpty {
                            let images: [UserInput.Image] = pending.images.compactMap { data in
                                guard let ciImage = CIImage(data: data) else { return nil }
                                return .ciImage(ciImage)
                            }
                            stream = activeSession.streamDetails(to: pending.text, images: images)
                        } else {
                            stream = activeSession.streamDetails(to: pending.text)
                        }

                        for try await event in stream {
                            try Task.checkCancellation()
                            if let streamingError = snapshot.streamingErrorPoller?() {
                                throw streamingError
                            }
                            switch event {
                            case .reasoning(let text):
                                if !text.isEmpty {
                                    emitEvent(.thinkingDelta(text))
                                }
                            case .chunk(let text):
                                if isInkling2 {
                                    let clean = inklingSanitizer.consume(text)
                                    if !clean.isEmpty {
                                        emitEvent(.delta(clean))
                                    }
                                } else if modelTraits.runtimeSplitsReasoning {
                                    if !text.isEmpty {
                                        emitEvent(.delta(text))
                                    }
                                } else {
                                    eventRouter?.consume(text, emit: emitEvent)
                                }
                            case .info(let info):
                                tokensPerSecond = info.tokensPerSecond
                            case .toolCall, .rejectedToolCall, .steering:
                                break
                            }
                        }
                    }

                    if let streamingError = snapshot.streamingErrorPoller?() {
                        throw streamingError
                    }

                    if isInkling2 {
                        let tail = inklingSanitizer.finish()
                        if !tail.isEmpty {
                            emitEvent(.delta(tail))
                        }
                    } else if !modelTraits.runtimeSplitsReasoning {
                        eventRouter?.finish(emit: emitEvent)
                    }

                    // Session has now incorporated this user/assistant turn.
                    let updatedSignature = priorSignature + [
                        PriorMessageKey(role: .user, text: pending.text),
                        PriorMessageKey(role: .assistant, text: emittedAssistantText),
                    ]
                    stateLock.withLock {
                        guard activeStreamToken == streamToken,
                              loadGeneration == snapshot.generation
                        else { return }
                        sessionKnownPriorSignature = updatedSignature
                    }
                    continuation.yield(.completed(tokensPerSecond: tokensPerSecond))
                    continuation.finish()
                } catch is CancellationError {
                    // Flush safe buffered carry without leaking partial close tags or reclassifying.
                    let inklingTail = inklingSanitizer.flushOnCancel()
                    if !inklingTail.isEmpty {
                        _ = continuation.yield(.delta(inklingTail))
                    }
                    eventRouter?.flushOnCancel { _ = continuation.yield($0) }
                    // Clear only if this stream still owns `session` so a superseded
                    // stream cancelled before entering cannot wipe a successor's session.
                    resetSessionIfOwned(by: streamToken)
                    continuation.yield(.completed(tokensPerSecond: nil))
                    continuation.finish()
                } catch let error as EngineError {
                    resetSessionIfOwned(by: streamToken)
                    continuation.finish(throwing: error)
                } catch {
                    resetSessionIfOwned(by: streamToken)
                    continuation.finish(throwing: EngineError.generationFailed(error.localizedDescription))
                }
            }
            stateLock.withLock {
                if activeStreamToken == streamToken {
                    activeStreamTask = task
                } else {
                    task.cancel()
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    nonisolated static func thinkingBudgetComponents(
        isInkling2: Bool,
        reasoningConfig: ReasoningConfig?,
        tokenizer: any Tokenizer,
        effort: ThinkingEffort
    ) -> GenerationComponents {
        let components = GenerationComponents()
        guard isInkling2,
              let reasoningConfig,
              reasoningConfig.budgetTransition != nil
        else { return components }
        do {
            let budget = try ThinkingBudgetConfiguration(
                maximumTokenCount: effort.maxThinkingTokens,
                minimumAnswerTokenCount: effort.minimumAnswerTokens)
            return try components.applyingThinkingBudget(
                budget,
                reasoning: reasoningConfig,
                tokenizer: tokenizer)
        } catch {
            return components
        }
    }

    nonisolated static func additionalContext(
        isInkling2: Bool,
        thinking: ThinkingConfig?,
        thinkingEnabled: Bool,
        thinkingEffort: ThinkingEffort = .high
    ) -> [String: any Sendable]? {
        if isInkling2 || thinking == .inklingFrames {
            let active = (thinking?.toggleable != true) || thinkingEnabled
            return active
                ? Inkling2.additionalContext(effort: thinkingEffort)
                : Inkling2.additionalContext(thinkingEnabled: false)
        }
        if let thinking, thinking.toggleable {
            return ["enable_thinking": thinkingEnabled]
        }
        return nil
    }
}
