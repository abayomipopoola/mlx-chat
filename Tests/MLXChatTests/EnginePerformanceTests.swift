import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import Testing
@testable import MLXChat

private struct MockTokenizer: Tokenizer {
    let eos: String?
    let eosID: Int?
    let encodedOffset: Int
    let emptyEncoding: Bool

    init(
        eos: String? = "<|im_end|>",
        eosID: Int? = 151_645,
        encodedOffset: Int = 0,
        emptyEncoding: Bool = false
    ) {
        self.eos = eos
        self.eosID = eosID
        self.encodedOffset = encodedOffset
        self.emptyEncoding = emptyEncoding
    }

    var bosToken: String? { nil }
    var eosToken: String? { eos }
    var unknownToken: String? { nil }

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        guard !emptyEncoding else { return [] }
        return text.utf8.map { Int($0) + encodedOffset }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }

    func convertTokenToId(_ token: String) -> Int? {
        token == eos ? eosID : nil
    }

    func convertIdToToken(_ id: Int) -> String? {
        id == eosID ? eos : nil
    }

    func applyChatTemplate(
        messages: [[String: any Sendable]],
        tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        [1, 2, 3]
    }
}

@Suite(.serialized)
struct EnginePerformanceTests {
    // MARK: - AppStorageKeys defaults

    @Test("Performance AppStorage keys and defaults are registered")
    func performanceKeysAndDefaults() {
        #expect(Keys.turboQuantKVEnabled == "performance.turboQuantKV")
        #expect(Keys.speculativeDecodingEnabled == "performance.speculativeDecoding")
        #expect(Keys.Defaults.turboQuantKVEnabled == true)
        #expect(Keys.Defaults.speculativeDecodingEnabled == true)
    }

    // MARK: - SpeculativeDecodingResolver candidates & exclusions

    @Test("SpeculativeDecodingResolver returns curated MTP and draft-model candidates")
    func curatedSpeculativeCandidates() throws {
        let emptyDir = try makeTempDirectory(prefix: "spec-empty")
        defer { try? FileManager.default.removeItem(at: emptyDir) }

        // Gemma 4 26B standard & QAT -> Gemma 4 Assistant MTP (shared KV, stateless)
        for repoID in [
            "mlx-community/gemma-4-26B-A4B-it-4bit",
            "mlx-community/gemma-4-26B-A4B-it-qat-4bit",
        ] {
            let model = ModelCatalog.importedModel(repoID: repoID)
            let candidates = SpeculativeDecodingResolver.candidates(
                for: model, localDirectory: emptyDir)
            #expect(candidates == [
                .mtp(
                    repoID: "mlx-community/gemma-4-26B-A4B-it-assistant-bf16",
                    blockSize: 4,
                    useVisionLanguageFactory: false,
                    requiresSharedTargetKV: true,
                    isStatefulMTP: false),
            ])
        }

        // LFM2.5 2.6B (official + community) -> DSpark MTP (stateful, private cache)
        for repoID in ["LiquidAI/LFM2.5-2.6B-MLX", "mlx-community/LFM2.5-2.6B-bf16"] {
            let model = ModelCatalog.importedModel(repoID: repoID)
            let candidates = SpeculativeDecodingResolver.candidates(
                for: model, localDirectory: emptyDir)
            #expect(candidates == [
                .mtp(
                    repoID: "LiquidAI/LFM2.5-2.6B-DSpark",
                    blockSize: 8,
                    useVisionLanguageFactory: false,
                    requiresSharedTargetKV: false,
                    isStatefulMTP: true),
            ])
        }

        // Qwen3-4B -> Qwen3-0.6B draft model
        let qwen3_4b = try #require(ModelCatalog.model(for: "mlx-community/Qwen3-4B-4bit"))
        #expect(SpeculativeDecodingResolver.candidates(
            for: qwen3_4b, localDirectory: emptyDir) == [
            .draftModel(
                repoID: "mlx-community/Qwen3-0.6B-4bit",
                estimatedBytes: 370_000_000,
                numDraftTokens: 5),
        ])

        // Llama 3.1 8B -> Llama 3.2 3B draft model
        let llama8b = try #require(ModelCatalog.model(for: "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit"))
        #expect(SpeculativeDecodingResolver.candidates(
            for: llama8b, localDirectory: emptyDir) == [
            .draftModel(
                repoID: "mlx-community/Llama-3.2-3B-Instruct-4bit",
                estimatedBytes: 1_950_000_000,
                numDraftTokens: 5),
        ])

        // Qwen3.5 9B without embedded MTP -> Qwen3.5 2B draft model only
        let qwen35_9b = try #require(ModelCatalog.model(for: "mlx-community/Qwen3.5-9B-4bit"))
        #expect(SpeculativeDecodingResolver.candidates(
            for: qwen35_9b, localDirectory: emptyDir) == [
            .draftModel(
                repoID: "mlx-community/Qwen3.5-2B-4bit",
                estimatedBytes: 1_850_000_000,
                numDraftTokens: 5),
        ])

        // Qwen3.5 9B WITH embedded MTP -> embedded MTP first, then draft fallback
        let mtpDir = try makeTempDirectory(prefix: "spec-qwen35-mtp")
        defer { try? FileManager.default.removeItem(at: mtpDir) }
        try writeIndexJSON(
            keys: ["model.layers.0.weight", "mtp.layers.0.weight"],
            in: mtpDir)
        #expect(SpeculativeDecodingResolver.candidates(
            for: qwen35_9b, localDirectory: mtpDir) == [
            .embeddedMTP(blockSize: 2, useVisionLanguageFactory: false),
            .draftModel(
                repoID: "mlx-community/Qwen3.5-2B-4bit",
                estimatedBytes: 1_850_000_000,
                numDraftTokens: 5),
        ])

        // Qwen3.6 VLM with embedded MTP -> uses vision-language factory
        let qwen36VLM = try #require(ModelCatalog.model(for: StreamedMoEInstall.qwen36.sourceRepoID))
        #expect(SpeculativeDecodingResolver.candidates(
            for: qwen36VLM, localDirectory: mtpDir) == [
            .embeddedMTP(blockSize: 2, useVisionLanguageFactory: true),
        ])

        // Ornith 1.5 35B (MLX) with embedded MTP -> text factory
        let ornithMLX = try #require(ModelCatalog.model(for: StreamedMoEInstall.ornith15.sourceRepoID))
        #expect(SpeculativeDecodingResolver.candidates(
            for: ornithMLX, localDirectory: mtpDir) == [
            .embeddedMTP(blockSize: 2, useVisionLanguageFactory: false),
        ])
    }

    @Test("SpeculativeDecodingResolver excludes Inkling 2 and SSD-streamed models")
    func speculativeExcludesInkling2AndSSD() throws {
        let mtpDir = try makeTempDirectory(prefix: "spec-exclude")
        defer { try? FileManager.default.removeItem(at: mtpDir) }
        try writeIndexJSON(keys: ["mtp.layers.0.weight"], in: mtpDir)

        let inkling = try #require(ModelCatalog.model(for: "thinkingmachines/Inkling-2-Mini"))
        let inklingSSD = try #require(ModelCatalog.model(for: MLXStreamedInstall.inkling2Mini4Bit.modelID))
        let streamedGemma = try #require(ModelCatalog.model(for: StreamedMoEInstall.standard.modelID))
        let streamedQwen36 = try #require(ModelCatalog.model(for: StreamedMoEInstall.qwen36.modelID))

        #expect(SpeculativeDecodingResolver.candidates(for: inkling, localDirectory: mtpDir).isEmpty)
        #expect(SpeculativeDecodingResolver.candidates(for: inklingSSD, localDirectory: mtpDir).isEmpty)
        #expect(SpeculativeDecodingResolver.candidates(for: streamedGemma, localDirectory: mtpDir).isEmpty)
        #expect(SpeculativeDecodingResolver.candidates(for: streamedQwen36, localDirectory: mtpDir).isEmpty)
    }

    @Test("hasEmbeddedMTPTensors detects index JSON and single-shard safetensors headers")
    func embeddedMTPTensorDetection() throws {
        // 1. Index JSON with "mtp." prefix
        let dirIndexMTP = try makeTempDirectory(prefix: "mtp-idx-1")
        defer { try? FileManager.default.removeItem(at: dirIndexMTP) }
        try writeIndexJSON(keys: ["model.embed_tokens.weight", "mtp.norm.weight"], in: dirIndexMTP)
        #expect(SpeculativeDecodingResolver.hasEmbeddedMTPTensors(in: dirIndexMTP))

        // 2. Index JSON with "model.mtp." prefix
        let dirIndexModelMTP = try makeTempDirectory(prefix: "mtp-idx-2")
        defer { try? FileManager.default.removeItem(at: dirIndexModelMTP) }
        try writeIndexJSON(keys: ["model.mtp.fc.weight"], in: dirIndexModelMTP)
        #expect(SpeculativeDecodingResolver.hasEmbeddedMTPTensors(in: dirIndexModelMTP))

        // 3. Index JSON without MTP keys
        let dirIndexNone = try makeTempDirectory(prefix: "mtp-idx-none")
        defer { try? FileManager.default.removeItem(at: dirIndexNone) }
        try writeIndexJSON(keys: ["model.layers.0.self_attn.q_proj.weight"], in: dirIndexNone)
        #expect(!SpeculativeDecodingResolver.hasEmbeddedMTPTensors(in: dirIndexNone))

        // 4. Single .safetensors header with "model.mtp." key
        let dirSingleMTP = try makeTempDirectory(prefix: "mtp-single-yes")
        defer { try? FileManager.default.removeItem(at: dirSingleMTP) }
        try writeMockSafetensors(
            header: [
                "model.layers.0.weight": ["dtype": "F16", "shape": [1], "data_offsets": [0, 2]],
                "model.mtp.layers.0.weight": ["dtype": "F16", "shape": [1], "data_offsets": [2, 4]],
            ],
            in: dirSingleMTP)
        #expect(SpeculativeDecodingResolver.hasEmbeddedMTPTensors(in: dirSingleMTP))

        // 5. Single .safetensors header without MTP keys
        let dirSingleNone = try makeTempDirectory(prefix: "mtp-single-no")
        defer { try? FileManager.default.removeItem(at: dirSingleNone) }
        try writeMockSafetensors(
            header: [
                "model.layers.0.weight": ["dtype": "F16", "shape": [1], "data_offsets": [0, 2]],
            ],
            in: dirSingleNone)
        #expect(!SpeculativeDecodingResolver.hasEmbeddedMTPTensors(in: dirSingleNone))
    }

    @Test("areTokenizersCompatible verifies EOS ID and probe token sequence")
    func tokenizerCompatibilityCheck() {
        let base = MockTokenizer()
        let identical = MockTokenizer()
        let differentEOS = MockTokenizer(eosID: 2)
        let differentEncoding = MockTokenizer(encodedOffset: 10)
        let empty = MockTokenizer(emptyEncoding: true)

        #expect(SpeculativeDecodingResolver.areTokenizersCompatible(main: base, draft: identical))
        #expect(!SpeculativeDecodingResolver.areTokenizersCompatible(main: base, draft: differentEOS))
        #expect(!SpeculativeDecodingResolver.areTokenizersCompatible(main: base, draft: differentEncoding))
        #expect(!SpeculativeDecodingResolver.areTokenizersCompatible(main: empty, draft: empty))
    }

    // MARK: - TurboQuant KV Configuration & GenerateParameters

    @Test("turboQuantKVCacheConfiguration enforces exclusions and builds turbo8v3 config")
    func turboQuantConfigurationRules() throws {
        // Disabled -> nil
        #expect(MLXEngine.turboQuantKVCacheConfiguration(
            enabled: false,
            isInkling2: false,
            requiresSharedTargetKV: false,
            maxContextTokens: nil) == nil)

        // Inkling 2 -> nil
        #expect(MLXEngine.turboQuantKVCacheConfiguration(
            enabled: true,
            isInkling2: true,
            requiresSharedTargetKV: false,
            maxContextTokens: nil) == nil)

        // Shared-KV MTP drafter -> nil
        #expect(MLXEngine.turboQuantKVCacheConfiguration(
            enabled: true,
            isInkling2: false,
            requiresSharedTargetKV: true,
            maxContextTokens: nil) == nil)

        // Standard enabled without capacity cap
        let unbounded = try #require(MLXEngine.turboQuantKVCacheConfiguration(
            enabled: true,
            isInkling2: false,
            requiresSharedTargetKV: false,
            maxContextTokens: nil))
        #expect(unbounded.capacity == nil)
        #expect(unbounded.compatibility == .allowPartial)
        #expect(unbounded.strategy.identifier == .turboQuant)

        // Enabled with explicit capacity cap
        let bounded = try #require(MLXEngine.turboQuantKVCacheConfiguration(
            enabled: true,
            isInkling2: false,
            requiresSharedTargetKV: false,
            maxContextTokens: 8_192))
        #expect(bounded.capacity?.maxTokens == 8_192)
        #expect(bounded.capacity?.preservedPrefixTokens == 4)
        #expect(bounded.compatibility == .allowPartial)
        #expect(bounded.strategy.identifier == .turboQuant)

        // Qwen4 MoE enables TurboQuant with unbounded capacity (ignoring maxContextTokens
        // because Qwen4's QSA sparse-attention indexer cannot rotate KV cache).
        let qwen4Turbo = try #require(MLXEngine.turboQuantKVCacheConfiguration(
            enabled: true,
            isInkling2: false,
            isQwen4MoE: true,
            requiresSharedTargetKV: false,
            maxContextTokens: 16_384))
        #expect(qwen4Turbo.capacity == nil)
        #expect(qwen4Turbo.compatibility == .allowPartial)
        #expect(qwen4Turbo.strategy.identifier == .turboQuant)
    }

    @Test("turboQuantStatusDescription and SpeculativeDecodingResolver.statusDescription reflect actual model support")
    func optimizationLeverStatusDescriptions() throws {
        let qwen4SSD = try #require(ModelCatalog.model(for: MLXStreamedInstall.qwen4_35B_A3B_4Bit.modelID))
        let qwen4MLX = try #require(ModelCatalog.model(for: MLXStreamedInstall.qwen4_35B_A3B_4Bit.sourceModelID))
        let inklingMLX = try #require(ModelCatalog.model(for: MLXStreamedInstall.inkling2Mini4Bit.sourceModelID))
        let inklingSSD = try #require(ModelCatalog.model(for: MLXStreamedInstall.inkling2Mini4Bit.modelID))
        let gturboGemma = try #require(ModelCatalog.model(for: StreamedMoEInstall.standard.modelID))
        let qwen3_4b = try #require(ModelCatalog.model(for: "mlx-community/Qwen3-4B-4bit"))
        let qwen36MLX = try #require(ModelCatalog.model(for: StreamedMoEInstall.qwen36.sourceRepoID))

        // TurboQuant status descriptions
        #expect(
            MLXEngine.turboQuantStatusDescription(for: nil, enabled: true)
                == "Applies to local MLX models on chats over 512 tokens.")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: qwen4SSD, enabled: true)
                == "Active for SSD · Qwen4 35B A3B on chats over 512 tokens.")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: qwen4SSD, enabled: false)
                == "Off for SSD · Qwen4 35B A3B.")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: qwen4MLX, enabled: true)
                == "Active for MLX · Qwen4 35B A3B on chats over 512 tokens.")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: qwen4MLX, enabled: false)
                == "Off for MLX · Qwen4 35B A3B.")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: inklingMLX, enabled: true)
                == "Not used by Inkling 2 Mini 4-bit (looped sliding KV cache).")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: inklingSSD, enabled: true)
                == "Not used by Inkling 2 Mini 4-bit (looped sliding KV cache).")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: gturboGemma, enabled: true)
                == "Not used by Gemma 4 26B A4B (.gturbo SSD backend uses fixed FP16 KV).")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: qwen3_4b, enabled: true)
                == "Active for Qwen3 4B on chats over 512 tokens.")
        #expect(
            MLXEngine.turboQuantStatusDescription(for: qwen3_4b, enabled: false)
                == "Off for Qwen3 4B.")

        // Speculative decoding status descriptions
        let emptyLookup: (String) -> URL? = { _ in nil }
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: nil, enabled: true, directoryLookup: emptyLookup)
                == "Uses a local draft or multi-token model when installed.")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: qwen4SSD, enabled: true, directoryLookup: emptyLookup)
                == "Not used by SSD-streamed models (SSD · Qwen4 35B A3B).")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: gturboGemma, enabled: true, directoryLookup: emptyLookup)
                == "Not used by SSD-streamed models (SSD · Gemma 4 26B A4B).")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: inklingMLX, enabled: true, directoryLookup: emptyLookup)
                == "Not used by Inkling 2 Mini 4-bit.")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: qwen4MLX, enabled: true, directoryLookup: emptyLookup)
                == "No compatible draft or MTP model available for Qwen4 35B A3B.")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: qwen3_4b, enabled: false, directoryLookup: emptyLookup)
                == "Off for Qwen3 4B.")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: qwen3_4b, enabled: true, directoryLookup: emptyLookup)
                == "Ready for Qwen3 4B once a compatible local draft model is installed.")

        let fakeDraftDir = URL(fileURLWithPath: "/tmp/fake-qwen3-0.6b", isDirectory: true)
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: qwen3_4b,
                enabled: true,
                directoryLookup: { repoID in
                    repoID == "mlx-community/Qwen3-0.6B-4bit" ? fakeDraftDir : nil
                })
                == "Active for Qwen3 4B.")

        let mtpDir = try makeTempDirectory(prefix: "spec-status-mtp")
        defer { try? FileManager.default.removeItem(at: mtpDir) }
        try writeIndexJSON(keys: ["model.layers.0.weight", "mtp.layers.0.weight"], in: mtpDir)
        let mtpLookup: (String) -> URL? = { repoID in
            repoID == qwen36MLX.huggingFaceRepoID ? mtpDir : nil
        }
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: qwen36MLX, enabled: true, directoryLookup: mtpLookup)
                == "Active for Qwen3.6 35B A3B.")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: qwen36MLX, enabled: false, directoryLookup: mtpLookup)
                == "Off for Qwen3.6 35B A3B.")

        // Apple Intelligence status captions
        #expect(
            MLXEngine.turboQuantStatusDescription(
                for: nil, enabled: true, isAppleIntelligence: true)
                == "Not used by Apple Intelligence.")
        #expect(
            SpeculativeDecodingResolver.statusDescription(
                for: nil, enabled: true, isAppleIntelligence: true, directoryLookup: emptyLookup)
                == "Not used by Apple Intelligence.")

        // Gemma 4 26B with active shared-KV MTP pauses TurboQuant truthfully
        let gemma4MLX = ModelCatalog.importedModel(repoID: "mlx-community/gemma-4-26B-A4B-it-4bit")
        let fakeAssistantDir = URL(fileURLWithPath: "/tmp/fake-gemma4-assistant", isDirectory: true)
        let gemmaAssistantLookup: (String) -> URL? = { repoID in
            repoID == "mlx-community/gemma-4-26B-A4B-it-assistant-bf16" ? fakeAssistantDir : nil
        }
        #expect(
            MLXEngine.turboQuantStatusDescription(
                for: gemma4MLX,
                enabled: true,
                speculativeEnabled: true,
                directoryLookup: gemmaAssistantLookup)
                == "Paused for \(gemma4MLX.pickerDisplayName) while Speculative Decoding shares the target KV cache.")
        #expect(
            MLXEngine.turboQuantStatusDescription(
                for: gemma4MLX,
                enabled: true,
                speculativeEnabled: false,
                directoryLookup: gemmaAssistantLookup)
                == "Active for \(gemma4MLX.pickerDisplayName) on chats over 512 tokens.")
    }

    @Test("buildGenerateParameters never combines kvCache with legacy maxKVSize")
    func generateParametersMutualExclusion() throws {
        let turbo = try #require(MLXEngine.turboQuantKVCacheConfiguration(
            enabled: true,
            isInkling2: false,
            requiresSharedTargetKV: false,
            maxContextTokens: 4_096))
        let streaming = StreamedMoERuntimeSettings(contextTokens: 4_096, expertCacheSlots: 16)

        // With kvCache -> maxKVSize MUST be nil
        let withTurbo = MLXEngine.buildGenerateParameters(
            temperature: 0.4,
            streamingSettings: streaming,
            kvCache: turbo)
        #expect(withTurbo.kvCache == turbo)
        #expect(withTurbo.maxKVSize == nil)
        #expect(withTurbo.maxTokens == 8192)
        #expect(withTurbo.prefill.stepSize == Inkling2StreamingConfig.defaultPrefillChunkSize)

        // Without kvCache + streaming -> maxKVSize set from streamingSettings
        let streamingOnly = MLXEngine.buildGenerateParameters(
            temperature: 0.2,
            streamingSettings: streaming,
            kvCache: nil)
        #expect(streamingOnly.kvCache == nil)
        #expect(streamingOnly.maxKVSize == 4_096)
        #expect(streamingOnly.maxTokens == 8192)
        #expect(streamingOnly.prefill.stepSize == Inkling2StreamingConfig.defaultPrefillChunkSize)

        // Standard without kvCache or streaming -> neither set
        let plain = MLXEngine.buildGenerateParameters(
            temperature: 0.7,
            streamingSettings: nil,
            kvCache: nil)
        #expect(plain.kvCache == nil)
        #expect(plain.maxKVSize == nil)
        #expect(plain.maxTokens == 8192)
    }

    // MARK: - Session reuse action policy

    @Test("sessionReuseAction selects direct reuse, forkExisting, forkWarmPrefix, or fresh")
    func sessionReusePolicyDecisions() {
        // Direct reuse when prior matches and config matches (even for stateful MTP)
        #expect(MLXEngine.sessionReuseAction(
            needsRebuild: false,
            activeConfigMatches: true,
            warmPrefixConfigMatches: true,
            sameConversation: true,
            hasPrior: true,
            usesStatefulMTP: false) == .reuseDirect)
        #expect(MLXEngine.sessionReuseAction(
            needsRebuild: false,
            activeConfigMatches: true,
            warmPrefixConfigMatches: false,
            sameConversation: true,
            hasPrior: true,
            usesStatefulMTP: true) == .reuseDirect)

        // Stateful MTP needing rebuild MUST start fresh (never rewind-fork)
        #expect(MLXEngine.sessionReuseAction(
            needsRebuild: true,
            activeConfigMatches: true,
            warmPrefixConfigMatches: true,
            sameConversation: true,
            hasPrior: true,
            usesStatefulMTP: true) == .fresh)

        // Regenerate / edit in same conversation with prior -> forkExisting
        #expect(MLXEngine.sessionReuseAction(
            needsRebuild: true,
            activeConfigMatches: true,
            warmPrefixConfigMatches: true,
            sameConversation: true,
            hasPrior: true,
            usesStatefulMTP: false) == .forkExisting)

        // New chat (different conversation or no prior) with warm prefix -> forkWarmPrefix
        #expect(MLXEngine.sessionReuseAction(
            needsRebuild: true,
            activeConfigMatches: true,
            warmPrefixConfigMatches: true,
            sameConversation: false,
            hasPrior: false,
            usesStatefulMTP: false) == .forkWarmPrefix)

        // New chat without warm prefix, matching active session config -> forkExisting
        #expect(MLXEngine.sessionReuseAction(
            needsRebuild: true,
            activeConfigMatches: true,
            warmPrefixConfigMatches: false,
            sameConversation: false,
            hasPrior: false,
            usesStatefulMTP: false) == .forkExisting)

        // Config changed (e.g. TurboQuant toggled or system prompt changed) -> fresh
        #expect(MLXEngine.sessionReuseAction(
            needsRebuild: true,
            activeConfigMatches: false,
            warmPrefixConfigMatches: false,
            sameConversation: true,
            hasPrior: true,
            usesStatefulMTP: false) == .fresh)
    }

    // MARK: - WiredBudgetPolicy

    @Test("wiredBudgetPolicy combines weights + resident slots and stays admissible")
    func wiredBudgetPolicySizing() {
        let weights = 500 * 1024 * 1024
        let slots: UInt64 = 128 * 1024 * 1024
        let policy = MLXEngine.wiredBudgetPolicy(weightBytes: weights, residentSlotBytes: slots)

        if let maxWorkingSet = GPU.maxRecommendedWorkingSetBytes(), maxWorkingSet > 0 {
            #expect(policy.cap == maxWorkingSet)
            #expect(policy.baseBytes == min(weights + Int(slots), maxWorkingSet))
        } else {
            #expect(policy.baseBytes == weights + Int(slots))
        }

        let activeSize = MLXEngine.activeWiredWorkspaceBytes(for: policy)
        #expect(policy.canAdmit(baseline: 0, activeSizes: [0], newSize: activeSize))

        // Oversized model still produces an admissible policy (no deadlock)
        let hugePolicy = MLXEngine.wiredBudgetPolicy(
            weightBytes: Int.max / 2,
            residentSlotBytes: UInt64(Int.max / 2))
        let hugeActive = MLXEngine.activeWiredWorkspaceBytes(for: hugePolicy)
        #expect(hugePolicy.canAdmit(baseline: 0, activeSizes: [0], newSize: hugeActive))
    }

    // MARK: - Live Metal end-to-end test on local Qwen3-0.6B-4bit

    @Test(
        "Live Metal: load, prewarm, warm-prefix fork, regenerate fork, TurboQuant (>512 tokens), toggle, unload",
        .timeLimit(.minutes(5)))
    func liveMetalPerformancePackFlow() async throws {
        let modelID = "mlx-community/Qwen3-0.6B-4bit"
        guard let catalogModel = ModelCatalog.model(for: modelID),
              let localDir = ModelStore.localMLXModelDirectory(for: modelID)
        else {
            Issue.record("Expected local \(modelID) to be present for live Metal test")
            return
        }

        let defaults = UserDefaults.standard
        let savedTurbo = defaults.object(forKey: Keys.turboQuantKVEnabled)
        let savedSpec = defaults.object(forKey: Keys.speculativeDecodingEnabled)
        let savedThinking = defaults.object(forKey: Keys.thinkingEnabled)
        defaults.set(true, forKey: Keys.turboQuantKVEnabled)
        defaults.set(true, forKey: Keys.speculativeDecodingEnabled)
        defaults.set(false, forKey: Keys.thinkingEnabled)
        defer {
            defaults.set(savedTurbo, forKey: Keys.turboQuantKVEnabled)
            defaults.set(savedSpec, forKey: Keys.speculativeDecodingEnabled)
            defaults.set(savedThinking, forKey: Keys.thinkingEnabled)
        }

        // Verify resolver returns nil when disabled without touching network.
        let engine = MLXEngine(model: catalogModel)
        try await engine.load { _ in }
        defer { engine.unload() }
        #expect(engine.isLoaded)

        // Wait for background prewarm to finish and populate warmPrefixSession.
        await engine.waitForPrewarmForTesting()
        #expect(engine.hasWarmPrefixSession, "Expected warm prefix session after prewarm on \(localDir.path)")

        let systemPrompt = PromptBuilder.currentSystemPrompt()
        let convA = UUID()
        let convB = UUID()

        // Turn 1: New chat on convA (forks warm prefix).
        let turn1 = try await collectStream(
            engine: engine,
            history: [EngineMessage(role: .user, text: "Reply with one word: hello.")],
            systemPrompt: systemPrompt,
            temperature: 0.1,
            conversationID: convA)
        #expect(!turn1.text.isEmpty)
        #expect((turn1.tokensPerSecond ?? 0) > 0)

        // Turn 2: Different conversation convB (forks warm prefix).
        let turn2 = try await collectStream(
            engine: engine,
            history: [EngineMessage(role: .user, text: "What is 2 + 2? Answer briefly.")],
            systemPrompt: systemPrompt,
            temperature: 0.1,
            conversationID: convB)
        #expect(!turn2.text.isEmpty)
        #expect((turn2.tokensPerSecond ?? 0) > 0)

        // Turn 3: Multi-turn follow-up on convB (reuses active session directly).
        let convBHistory = [
            EngineMessage(role: .user, text: "What is 2 + 2? Answer briefly."),
            EngineMessage(role: .assistant, text: turn2.text),
            EngineMessage(role: .user, text: "Add 1 to that."),
        ]
        let turn3 = try await collectStream(
            engine: engine,
            history: convBHistory,
            systemPrompt: systemPrompt,
            temperature: 0.1,
            conversationID: convB)
        #expect(!turn3.text.isEmpty)
        #expect((turn3.tokensPerSecond ?? 0) > 0)

        // Turn 4: Regenerate / edited prior on convB (forks existing session).
        let editedConvB = [
            EngineMessage(role: .user, text: "What is 2 + 2? Answer briefly."),
            EngineMessage(role: .assistant, text: "4"),
            EngineMessage(role: .user, text: "Multiply that by 3."),
        ]
        let turn4 = try await collectStream(
            engine: engine,
            history: editedConvB,
            systemPrompt: systemPrompt,
            temperature: 0.1,
            conversationID: convB)
        #expect(!turn4.text.isEmpty)
        #expect((turn4.tokensPerSecond ?? 0) > 0)

        // Turn 5: >512-token prompt so TurboQuant compressionStart (512) actually engages.
        let filler = String(
            repeating: "The quick brown fox jumps over the lazy dog near the river bank. ",
            count: 60)
        let longPrompt = filler + "\nIn one short sentence, what animal jumped over the dog?"
        let turn5 = try await collectStream(
            engine: engine,
            history: [EngineMessage(role: .user, text: longPrompt)],
            systemPrompt: systemPrompt,
            temperature: 0.1,
            conversationID: UUID())
        #expect(!turn5.text.isEmpty)
        #expect((turn5.tokensPerSecond ?? 0) > 0)

        // Turn 6: Dynamically toggle TurboQuant OFF without reloading model.
        defaults.set(false, forKey: Keys.turboQuantKVEnabled)
        let turn6 = try await collectStream(
            engine: engine,
            history: [EngineMessage(role: .user, text: "Say OK.")],
            systemPrompt: systemPrompt,
            temperature: 0.1,
            conversationID: convB)
        #expect(!turn6.text.isEmpty)
        #expect((turn6.tokensPerSecond ?? 0) > 0)

        engine.unload()
        #expect(!engine.isLoaded)
        #expect(!engine.hasWarmPrefixSession)

        // Verify SpeculativeDecodingResolver.resolve disabled short-circuit,
        // missing local dir fallback, and live draft-model + tokenizer check.
        let mainContainer = try await LLMModelFactory.shared.loadContainer(
            from: localDir,
            using: HuggingFaceTokenizerLoader())
        let qwen3_4b = try #require(ModelCatalog.model(for: "mlx-community/Qwen3-4B-4bit"))

        var lookupCalledWhenDisabled = false
        let disabledResult = await SpeculativeDecodingResolver.resolve(
            for: qwen3_4b,
            localDirectory: localDir,
            mainContainer: mainContainer,
            mainWeightBytes: 400_000_000,
            enabled: false,
            directoryLookup: { _ in
                lookupCalledWhenDisabled = true
                return localDir
            })
        #expect(disabledResult == nil)
        #expect(!lookupCalledWhenDisabled)

        let missingResult = await SpeculativeDecodingResolver.resolve(
            for: qwen3_4b,
            localDirectory: localDir,
            mainContainer: mainContainer,
            mainWeightBytes: 400_000_000,
            enabled: true,
            directoryLookup: { _ in nil })
        #expect(missingResult == nil)

        let resolvedDraft = try #require(await SpeculativeDecodingResolver.resolve(
            for: qwen3_4b,
            localDirectory: localDir,
            mainContainer: mainContainer,
            mainWeightBytes: 400_000_000,
            enabled: true,
            directoryLookup: { repoID in
                repoID == "mlx-community/Qwen3-0.6B-4bit" ? localDir : nil
            }))
        #expect(resolvedDraft.id == "draft:mlx-community/Qwen3-0.6B-4bit:5")
        #expect(!resolvedDraft.requiresSharedTargetKV)
        #expect(!resolvedDraft.isStatefulMTP)
        #expect(resolvedDraft.config.numDraftTokens == 5)
    }

    // MARK: - Helpers

    private func collectStream(
        engine: MLXEngine,
        history: [EngineMessage],
        systemPrompt: String,
        temperature: Double,
        conversationID: UUID
    ) async throws -> (text: String, tokensPerSecond: Double?) {
        var content = ""
        var tps: Double?
        for try await event in engine.stream(
            history: history,
            systemPrompt: systemPrompt,
            temperature: temperature,
            conversationID: conversationID
        ) {
            switch event {
            case .delta(let delta): content += delta
            case .thinkingDelta, .thinkingReclassified, .prefill: break
            case .completed(let speed): tps = speed
            }
        }
        return (content.trimmingCharacters(in: .whitespacesAndNewlines), tps)
    }

    private func makeTempDirectory(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    private func writeIndexJSON(keys: [String], in directory: URL) throws {
        var weightMap: [String: String] = [:]
        for key in keys {
            weightMap[key] = "model-00001-of-00001.safetensors"
        }
        let data = try JSONSerialization.data(withJSONObject: ["weight_map": weightMap])
        try data.write(to: directory.appendingPathComponent("model.safetensors.index.json"))
    }

    private func writeMockSafetensors(header: [String: Any], in directory: URL) throws {
        let headerData = try JSONSerialization.data(withJSONObject: header)
        var lengthLE = UInt64(headerData.count).littleEndian
        var fileData = Data(bytes: &lengthLE, count: 8)
        fileData.append(headerData)
        fileData.append(Data([0, 0, 0, 0]))
        try fileData.write(to: directory.appendingPathComponent("model.safetensors"))
    }
}
