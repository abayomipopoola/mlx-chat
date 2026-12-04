import Foundation
import Testing
import TurboFieldfare
@testable import MLXChat

/// Contract: catalog integrity — ids are unique, the default engine needs no
/// download, and every curated entry carries a plausible size and context window.
@Suite struct CatalogTests {
    @Test func idsAreUnique() {
        let ids = ModelCatalog.models.map(\.id)
        #expect(Set(ids).count == ids.count)
    }

    @Test func defaultEngineIsAppleIntelligence() {
        #expect(Keys.Defaults.selectedModelID == appleIntelligenceEngineID)
    }

    @Test func entriesHavePositiveSizeAndContext() {
        for model in ModelCatalog.models {
            #expect(model.sizeGB > 0, "\(model.id) has no download size")
            #expect(model.ctxTokens > 0, "\(model.id) has no context window")
        }
    }

    @Test func ternaryBonsaiImportedModelSupportsThinkingToggle() {
        let model = ModelCatalog.importedModel(
            repoID: "prism-ml/Ternary-Bonsai-27B-mlx-2bit")

        #expect(model.supportsThinkingToggle)
        #expect(model.thinking?.open == "<think>")
        #expect(model.thinking?.close == "</think>")
        #expect(model.thinking?.startsInside == true)
        #expect(model.ctxTokens == 262_144)
        #expect(model.extraEOSTokens.contains("<|im_end|>"))
    }

    @Test func ternaryBonsaiCapabilitiesUpgradeExistingImport() {
        let staleImport = CatalogModel(
            id: "prism-ml/Ternary-Bonsai-27B-mlx-2bit",
            displayName: "Ternary-Bonsai-27B-mlx-2bit",
            sizeGB: 0,
            ctxTokens: 8_192,
            quantLabel: "MLX",
            category: .imported,
            blurb: "Imported from HuggingFace.",
            extraEOSTokens: [],
            thinking: nil)

        let upgraded = ModelCatalog.applyingKnownCapabilities(to: staleImport)

        #expect(upgraded.supportsThinkingToggle)
        #expect(upgraded.thinking?.startsInside == true)
    }

    @Test func bonsai2EntriesAreTernaryVisionModelsWithQwenThinking() {
        for id in [
            "prism-ml/Ternary-Bonsai-2-9B-mlx-2bit",
            "prism-ml/Ternary-Bonsai-2-27B-mlx-2bit",
        ] {
            let model = ModelCatalog.model(for: id)
            #expect(model?.backend == .mlx)
            #expect(model?.supportsVision == true)
            #expect(model?.supportsThinkingToggle == true)
            #expect(model?.thinking?.startsInside == true)
            #expect(model?.ctxTokens == 262_144)
            #expect(model?.extraEOSTokens.isSuperset(of: ["<|im_end|>", "<|endoftext|>"]) == true)
            #expect(model.map { ModelCatalog.familyID(for: $0) } == "bonsai")
        }
        #expect(ModelCatalog.family(for: "bonsai") != nil)
    }

    @Test func importedPrismHadamardPackGetsQwenThinkingAndLongContext() {
        let config = Data(#"{"model_type":"prism_hadamard_qwen35","vision_config":{}}"#.utf8)
        let model = ModelCatalog.importedModel(
            repoID: "someone/Ternary-Bonsai-2-4B-mlx-2bit", supportsVision: true,
            configJSON: config)

        #expect(model.supportsThinkingToggle)
        #expect(model.thinking?.startsInside == true)
        #expect(model.ctxTokens == 262_144)
        #expect(model.extraEOSTokens.isSuperset(of: ["<|im_end|>", "<|endoftext|>"]))
    }

    @Test func ornithImportedModelUsesQwenThinkingProtocol() {
        for repoID in [
            "mlx-community/Ornith-1.0-9B-4bit",
            "ornith-ai/Ornith-1.5-9B-MLX-4bit",
            "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
        ] {
            let model = ModelCatalog.importedModel(repoID: repoID)

            #expect(model.supportsThinkingToggle, "thinking toggle for \(repoID)")
            #expect(model.thinking?.open == "<think>")
            #expect(model.thinking?.close == "</think>")
            #expect(model.thinking?.startsInside == true)
            #expect(model.ctxTokens == 262_144)
            #expect(model.extraEOSTokens.contains("<|im_end|>"))
            #expect(model.extraEOSTokens.contains("<|endoftext|>"))
        }
    }

    @Test func ornithCapabilitiesUpgradeExistingImport() {
        let staleImport = ModelCatalog.importedModel(repoID: "owner/Unrelated-Model")
        let ornith = CatalogModel(
            id: "DreamFoundries/Ornith-1.0-9B-4bit",
            displayName: "Ornith-1.0-9B-4bit",
            sizeGB: staleImport.sizeGB,
            ctxTokens: staleImport.ctxTokens,
            quantLabel: staleImport.quantLabel,
            category: staleImport.category,
            blurb: staleImport.blurb,
            extraEOSTokens: staleImport.extraEOSTokens,
            thinking: nil)

        let upgraded = ModelCatalog.applyingKnownCapabilities(to: ornith)

        #expect(upgraded.supportsThinkingToggle)
        #expect(upgraded.thinking?.startsInside == true)
    }

    @Test func ornith15DenseImportIsNotAStreamedMoESource() {
        let model = ModelCatalog.importedModel(
            repoID: "ornith-ai/Ornith-1.5-9B-MLX-4bit")

        #expect(model.backend == .mlx)
        #expect(!StreamedMoEInstall.supportsSSDStreaming(sourceModelID: model.id))
        #expect(ModelDownloadMode.availableModes(for: model.id) == [.mlx])
    }

    @Test func ornith15CatalogModelsUseQwenThinkingProtocol() {
        for id in [
            "ornith-ai/Ornith-1.5-9B-MLX-4bit",
            "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
            StreamedMoEInstall.ornith15.modelID,
        ] {
            let model = ModelCatalog.model(for: id)
            #expect(model?.supportsThinkingToggle == true, "thinking toggle for \(id)")
            #expect(model?.thinking?.startsInside == true)
            #expect(model?.extraEOSTokens.contains("<|im_end|>") == true)
            #expect(model.map { ModelCatalog.familyID(for: $0) } == "ornith")
        }
        #expect(ModelCatalog.families.contains { $0.id == "ornith" })
    }

    @Test func qwen35ConfigInfersThinkingOnUnknownImport() {
        let config = Data(#"{"model_type":"qwen3_5","text_config":{}}"#.utf8)
        let model = ModelCatalog.importedModel(
            repoID: "owner/Some-Qwen35-Finetune", configJSON: config)

        #expect(model.supportsThinkingToggle)
        #expect(model.thinking?.startsInside == true)
        #expect(model.ctxTokens == 262_144)
    }

    @Test func legacyCatalogModelDecodesWithoutSupportsVision() throws {
        // Old UserDefaults payload before the vision field existed.
        let legacy = """
            {
              "id": "mlx-community/Old-Model-4bit",
              "displayName": "Old Model",
              "sizeGB": 1.5,
              "ctxTokens": 8192,
              "quantLabel": "4-bit",
              "category": "general",
              "blurb": "Legacy entry.",
              "extraEOSTokens": [],
              "thinking": null
            }
            """
        let model = try JSONDecoder().decode(CatalogModel.self, from: Data(legacy.utf8))
        #expect(model.supportsVision == false)
        #expect(model.backend == .mlx)
        #expect(model.sourceRepoID == nil)
        #expect(model.installRestriction == nil)
        #expect(model.id == "mlx-community/Old-Model-4bit")
    }

    @Test func allPinnedMoEVariantsUseStreamedMoEBackend() {
        for variant in StreamedMoEInstall.variants {
            let streamed = ModelCatalog.model(for: variant.modelID)
            #expect(streamed?.backend == .streamedMoE)
            #expect(StreamedMoERuntimeSettings.allowedContextTokens.contains(
                streamed?.runtimeContextTokens ?? 0))
            #expect(streamed?.ctxTokens
                == variant.architecture.expectedArchitecture.maxPositionEmbeddings)
            #expect(streamed?.supportsVision == false)
        }

        let dense = ModelCatalog.model(for: "mlx-community/gemma-4-12B-it-4bit")
        #expect(dense?.backend == .mlx)
        #expect(dense?.runtimeContextTokens == dense?.ctxTokens)
    }

    @Test func streamedInstallAndOrdinaryMLXCheckpointHaveDistinctIdentities() {
        for variant in StreamedMoEInstall.variants {
            let streamed = ModelCatalog.model(for: variant.modelID)
            let ordinary = ModelCatalog.model(for: variant.sourceRepoID)

            #expect(variant.modelID != variant.sourceRepoID)
            #expect(streamed?.backend == .streamedMoE)
            #expect(ordinary?.backend == .mlx)
            #expect(streamed?.id != ordinary?.id)
            #expect(streamed?.pickerDisplayName.hasPrefix("SSD ·") == true)
            #expect(ordinary?.pickerDisplayName.hasPrefix("MLX ·") == true)
            #expect(StreamedMoEInstall.supportsSSDStreaming(
                sourceModelID: ordinary?.id ?? ""))
        }
    }

    @Test func visionCatalogModelRoundTripsSupportsVision() throws {
        let original = CatalogModel(
            id: "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
            displayName: "Qwen2.5 VL 7B",
            sizeGB: 5.25,
            ctxTokens: 128_000,
            quantLabel: "4-bit",
            category: .general,
            blurb: "Vision-language model.",
            extraEOSTokens: ["<|im_end|>"],
            thinking: nil,
            supportsVision: true)
        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(CatalogModel.self, from: data)
        #expect(decoded.supportsVision == true)
        #expect(decoded.id == original.id)
        #expect(decoded.displayName == original.displayName)
    }

    @Test func qwen25VLFamilyMapsFromDisplayName() {
        let model = ModelCatalog.model(for: "mlx-community/Qwen2.5-VL-7B-Instruct-4bit")
        #expect(model?.supportsVision == true)
        #expect(model.map { ModelCatalog.familyID(for: $0) } == "qwen25vl")
    }

    @Test func qwen36OffersVisionMLXAndTextOnlySSDIdentities() {
        let mlx = ModelCatalog.model(for: StreamedMoEInstall.qwen36.sourceRepoID)
        let ssd = ModelCatalog.model(for: StreamedMoEInstall.qwen36.modelID)

        #expect(mlx?.backend == .mlx)
        #expect(mlx?.supportsVision == true)
        #expect(mlx.map { ModelCatalog.familyID(for: $0) } == "qwen36")
        #expect(ssd?.backend == .streamedMoE)
        #expect(ssd?.supportsVision == false)
        #expect(ssd?.supportsThinkingToggle == true)
        #expect(mlx?.pickerDisplayName == "MLX · Qwen3.6 35B A3B")
        #expect(ssd?.pickerDisplayName == "SSD · Qwen3.6 35B A3B")
    }

    @Test func ornith15OffersTextOnlyMLXAndSSDIdentities() {
        let mlx = ModelCatalog.model(for: StreamedMoEInstall.ornith15.sourceRepoID)
        let ssd = ModelCatalog.model(for: StreamedMoEInstall.ornith15.modelID)

        #expect(mlx?.backend == .mlx)
        #expect(mlx?.supportsVision == false)
        #expect(mlx.map { ModelCatalog.familyID(for: $0) } == "ornith")
        #expect(ssd?.backend == .streamedMoE)
        #expect(ssd?.supportsVision == false)
        #expect(ssd?.supportsThinkingToggle == true)
        #expect(ssd.map { ModelCatalog.familyID(for: $0) } == "ornith")
        #expect(mlx?.pickerDisplayName == "MLX · Ornith 1.5 35B A3B")
        #expect(ssd?.pickerDisplayName == "SSD · Ornith 1.5 35B A3B")
    }

    @Test func lfm25CatalogOffersEveryOfficialPrecisionAndCommunityBF16() {
        let official = ModelCatalog.model(for: "LiquidAI/LFM2.5-2.6B-MLX")
        let community = ModelCatalog.model(for: "mlx-community/LFM2.5-2.6B-bf16")
        let officialVariants = ModelCatalog.models.filter {
            $0.huggingFaceRepoID == "LiquidAI/LFM2.5-2.6B-MLX"
        }
        let supported = officialVariants.filter { $0.installRestriction == nil }
        let restricted = officialVariants.filter { $0.installRestriction != nil }

        #expect(official?.sourceSubfolder == "4bit")
        #expect(official?.ctxTokens == 131_072)
        #expect(official?.thinking?.startsInside == true)
        #expect(official?.supportsThinking == true)
        #expect(official?.supportsThinkingToggle == false)
        #expect(official.map { ModelCatalog.familyID(for: $0) } == "lfm25")
        #expect(community?.sourceSubfolder == nil)
        #expect(community?.ctxTokens == 131_072)
        #expect(community?.thinking?.startsInside == true)
        #expect(community.map { ModelCatalog.familyID(for: $0) } == "lfm25")
        #expect(officialVariants.count == 8)
        #expect(Set(supported.compactMap(\.sourceSubfolder)) == ["4bit", "5bit", "6bit", "8bit", "bf16"])
        #expect(Set(restricted.compactMap(\.sourceSubfolder)) == ["mxfp4", "mxfp8", "nvfp4"])
    }

    @Test func catalogModelVariantSourceRoundTrips() throws {
        let original = ModelCatalog.model(for: "LiquidAI/LFM2.5-2.6B-MLX@5bit")!
        let data = try JSONEncoder().encode(original)
        let decoded = try JSONDecoder().decode(CatalogModel.self, from: data)

        #expect(decoded.sourceSubfolder == "5bit")
        #expect(decoded.sourceRepoID == "LiquidAI/LFM2.5-2.6B-MLX")
        #expect(decoded.hugginFaceURL.absoluteString.hasSuffix("/tree/main/5bit"))
    }

    @Test func gemmaSSDReportsVisionOnlyWhenCompanionPackIsPresent() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mlx-vision-probe-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let text = root.appendingPathComponent("Gemma4-26B-A4B.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: text, withIntermediateDirectories: true)
        let gemma = ModelCatalog.model(for: StreamedMoEInstall.standard.modelID)!
        #expect(gemma.supportsVision == false)
        #expect(
            StreamedMoEInstall.applyingVisionPackPresence(to: gemma, directory: text)
                .supportsVision == false)

        let companion = try VisionPackLocation.companionURL(forTextModel: text)
        try FileManager.default.createDirectory(at: companion, withIntermediateDirectories: true)
        try Data("{}".utf8).write(
            to: companion.appendingPathComponent("manifest.json"))
        #expect(
            StreamedMoEInstall.applyingVisionPackPresence(to: gemma, directory: text)
                .supportsVision == true)

        let qwen = ModelCatalog.model(for: StreamedMoEInstall.qwen36.modelID)!
        let qwenDir = root.appendingPathComponent(
            "Qwen3.6-35B-A3B.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: qwenDir, withIntermediateDirectories: true)
        let qwenCompanion = try VisionPackLocation.companionURL(forTextModel: qwenDir)
        try FileManager.default.createDirectory(
            at: qwenCompanion, withIntermediateDirectories: true)
        try Data("{}".utf8).write(
            to: qwenCompanion.appendingPathComponent("manifest.json"))
        #expect(
            StreamedMoEInstall.applyingVisionPackPresence(to: qwen, directory: qwenDir)
                .supportsVision == false)
        #expect(qwen.supportsVision == false)

        let qatText = root.appendingPathComponent(
            "Gemma4-26B-A4B-QAT.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: qatText, withIntermediateDirectories: true)
        let qat = ModelCatalog.model(for: StreamedMoEInstall.qat.modelID)!
        #expect(qat.supportsVision == false)
        #expect(
            StreamedMoEInstall.applyingVisionPackPresence(to: qat, directory: qatText)
                .supportsVision == false)
        let qatCompanion = try VisionPackLocation.companionURL(forTextModel: qatText)
        #expect(qatCompanion.lastPathComponent == "Gemma4-26B-A4B-QAT.vision.gturbo")
        try FileManager.default.createDirectory(
            at: qatCompanion, withIntermediateDirectories: true)
        try Data("{}".utf8).write(
            to: qatCompanion.appendingPathComponent("manifest.json"))
        #expect(
            StreamedMoEInstall.applyingVisionPackPresence(to: qat, directory: qatText)
                .supportsVision == true)

        let ornith = ModelCatalog.model(for: StreamedMoEInstall.ornith15.modelID)!
        let ornithDir = root.appendingPathComponent(
            "Ornith-1.5-35B-A3B.gturbo", isDirectory: true)
        try FileManager.default.createDirectory(at: ornithDir, withIntermediateDirectories: true)
        let ornithCompanion = try VisionPackLocation.companionURL(forTextModel: ornithDir)
        try FileManager.default.createDirectory(
            at: ornithCompanion, withIntermediateDirectories: true)
        try Data("{}".utf8).write(
            to: ornithCompanion.appendingPathComponent("manifest.json"))
        #expect(
            StreamedMoEInstall.applyingVisionPackPresence(to: ornith, directory: ornithDir)
                .supportsVision == false)
        #expect(ornith.supportsVision == false)
    }

    @Test func flintCatalogEntryOffersOnlySSDStreamedMode() {
        let source = ModelCatalog.model(for: StreamedMoEInstall.flint.sourceRepoID)
        let streamed = ModelCatalog.model(for: StreamedMoEInstall.flint.modelID)

        #expect(source?.backend == .mlx)
        #expect(source?.installRestriction != nil)
        #expect(source.map { ModelCatalog.familyID(for: $0) } == "flint")
        #expect(ModelDownloadMode.availableModes(for: StreamedMoEInstall.flint.sourceRepoID) == [.ssdStreamed])
        #expect(streamed?.backend == .streamedMoE)
        #expect(streamed?.supportsVision == false)
        #expect(streamed?.supportsThinking == true)
        #expect(streamed?.supportsThinkingToggle == false)
        #expect(streamed?.thinking?.startsInside == false)
        #expect(streamed.map { ModelCatalog.familyID(for: $0) } == "flint")
    }

    @Test func qwen4CatalogPairsMLXAndSSDStreamedEntries() {
        let variant = MLXStreamedInstall.qwen4_35B_A3B_4Bit
        let mlx = ModelCatalog.model(for: variant.sourceModelID)
        let ssd = ModelCatalog.model(for: variant.modelID)

        #expect(ModelCatalog.family(for: "qwen4") != nil)
        #expect(mlx?.backend == .mlx)
        #expect(mlx?.ctxTokens == 1_048_576)
        #expect(mlx?.supportsVision == true)
        #expect(mlx?.supportsThinkingToggle == true)
        #expect(mlx?.thinking?.startsInside == true)
        #expect(mlx?.extraEOSTokens.isSuperset(of: ["<|im_end|>", "<|endoftext|>"]) == true)
        #expect(mlx.map { ModelCatalog.familyID(for: $0) } == "qwen4")
        #expect(mlx?.pickerDisplayName == "MLX · Qwen4 35B A3B")
        #expect(MLXStreamedInstall.supportsSSDStreaming(sourceModelID: variant.sourceModelID))

        #expect(ssd?.backend == .mlxStreamed)
        #expect(ssd?.sourceRepoID == variant.sourceModelID)
        #expect(ssd?.ctxTokens == 1_048_576)
        #expect(ssd?.supportsVision == true)
        #expect(ssd?.supportsThinkingToggle == true)
        #expect(ssd?.thinking?.startsInside == true)
        #expect(ssd.map { ModelCatalog.familyID(for: $0) } == "qwen4")
        #expect(ssd?.pickerDisplayName == "SSD · Qwen4 35B A3B")

        // Uniform 40-layer architecture: loop-weighting must not halve any layer's slots.
        let expected16 = UInt64(16 * 40) * 1_769_472
        #expect(variant.expertCacheBytes(forSlots: 16, loopWeighted: true) == expected16)
        #expect(variant.expertCacheBytes(forSlots: 16, loopWeighted: false) == expected16)
        #expect(ssd?.blurb.contains("4K–32K") == false)
    }

    @Test func mlxStreamedVariantsExposeContextCapSlotsAndClamping() throws {
        let qwen4 = MLXStreamedInstall.qwen4_35B_A3B_4Bit
        let inkling = MLXStreamedInstall.inkling2Mini4Bit

        #expect(qwen4.supportsFixedContextCap == false)
        #expect(qwen4.allowedExpertCacheSlots == [8, 16, 32, 64, 128, 256])
        #expect(qwen4.residentCoreBytes == 1_622_000_000)
        #expect(qwen4.lazyVisionBytes == 893_000_000)

        #expect(inkling.supportsFixedContextCap == true)
        #expect(inkling.allowedExpertCacheSlots == [8, 16, 32, 64, 128])
        #expect(inkling.lazyVisionBytes == 0)

        // Variant-aware slot lookup honors 256 for Qwen4 and clamps 256 -> 128 for Inkling 2
        // without clobbering the stored UserDefaults preference.
        let suiteName = "MLXChatTests.MLXStreamedSlots.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let gib: UInt64 = 1_073_741_824
        defaults.set(256, forKey: Keys.mlxStreamedExpertCacheSlots)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: qwen4, defaults: defaults, physicalMemoryBytes: 36 * gib) == 256)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: inkling, defaults: defaults, physicalMemoryBytes: 36 * gib) == 128)
        #expect(defaults.object(forKey: Keys.mlxStreamedExpertCacheSlots) as? Int == 256)

        // Unrecognized values fall back to the RAM-based recommendation.
        defaults.set(24, forKey: Keys.mlxStreamedExpertCacheSlots)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: qwen4, defaults: defaults, physicalMemoryBytes: 36 * gib) == 64)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: inkling, defaults: defaults, physicalMemoryBytes: 36 * gib) == 64)

        // Qwen4 SSD reports its full 1M context rather than clamping to the 4K–32K picker;
        // Inkling 2 SSD remains bounded to the 4K–32K context picker.
        let qwen4SSD = try #require(ModelCatalog.model(for: qwen4.modelID))
        let inklingSSD = try #require(ModelCatalog.model(for: inkling.modelID))
        #expect(qwen4SSD.runtimeContextTokens == 1_048_576)
        #expect(StreamedMoERuntimeSettings.allowedContextTokens.contains(
            inklingSSD.runtimeContextTokens))
    }

    @Test func applyingKnownCapabilitiesUpgradesVisionFromConfigJSON() {
        let staleImport = CatalogModel(
            id: "someone/Custom-Qwen4-35B",
            displayName: "Custom-Qwen4-35B",
            sizeGB: 0,
            ctxTokens: 8_192,
            quantLabel: "MLX",
            category: .imported,
            blurb: "Imported from HuggingFace.",
            extraEOSTokens: [],
            thinking: nil,
            supportsVision: false)
        let qwen4VisionConfig = Data(
            #"{"model_type":"qwen4_moe","vision_config":{"depth":27,"hidden_size":1152}}"#.utf8)
        let upgradedQwen4 = ModelCatalog.applyingKnownCapabilities(
            to: staleImport, configJSON: qwen4VisionConfig)
        #expect(upgradedQwen4.supportsVision == true)
        #expect(upgradedQwen4.ctxTokens == 1_048_576)

        let genericVisionConfig = Data(
            #"{"model_type":"gemma3","vision_config":{"hidden_size":1152}}"#.utf8)
        let upgradedGeneric = ModelCatalog.applyingKnownCapabilities(
            to: staleImport, configJSON: genericVisionConfig)
        #expect(upgradedGeneric.supportsVision == true)
    }

    @Test func expertCacheBytesPerSlotMatchesInstalledManifests() throws {
        // Checked only where the install exists; the constants stay pinned.
        for variant in StreamedMoEInstall.variants {
            let url = variant.managedDirectory.appendingPathComponent("manifest.json")
            guard let data = try? Data(contentsOf: url),
                  let manifest = try JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let stride = manifest["expertStride"] as? Int,
                  let files = manifest["files"] as? [String: Any] else { continue }
            let layers = files.keys.filter { $0.hasPrefix("packed_experts/layer_") }.count
            #expect(variant.architecture.expertCacheBytesPerSlot == UInt64(stride * layers),
                    "\(variant.displayName)")
        }
        #expect(StreamedMoEArchitecture.lfm2moe.expertCacheBytesPerSlot
                > 2 * StreamedMoEArchitecture.flint.expertCacheBytesPerSlot)
    }

    @Test func mlxStreamedPerModelPresetsIsolationAndSlowNotices() throws {
        let qwen4 = MLXStreamedInstall.qwen4_35B_A3B_4Bit
        let inkling = MLXStreamedInstall.inkling2Mini4Bit
        let gib: UInt64 = 1_073_741_824

        // RAM-aware per-variant expert cache recommendations.
        #expect(qwen4.recommendedExpertCacheSlots(physicalMemoryBytes: 36 * gib) == 64)
        #expect(qwen4.recommendedExpertCacheSlots(physicalMemoryBytes: 24 * gib) == 64)
        #expect(qwen4.recommendedExpertCacheSlots(physicalMemoryBytes: 16 * gib) == 32)
        #expect(qwen4.recommendedExpertCacheSlots(physicalMemoryBytes: 8 * gib) == 16)

        #expect(inkling.recommendedExpertCacheSlots(physicalMemoryBytes: 64 * gib) == 128)
        #expect(inkling.recommendedExpertCacheSlots(physicalMemoryBytes: 32 * gib) == 64)
        #expect(inkling.recommendedExpertCacheSlots(physicalMemoryBytes: 24 * gib) == 32)
        #expect(inkling.recommendedExpertCacheSlots(physicalMemoryBytes: 16 * gib) == 16)
        #expect(inkling.recommendedExpertCacheSlots(physicalMemoryBytes: 8 * gib) == 8)

        #expect(inkling.recommendedContextTokens(physicalMemoryBytes: 24 * gib) == 8_192)
        #expect(inkling.recommendedContextTokens(physicalMemoryBytes: 16 * gib) == 4_096)

        let suiteName = "MLXChatTests.MLXStreamedPerModel.\(UUID().uuidString)"
        let defaults = try #require(UserDefaults(suiteName: suiteName))
        defer { defaults.removePersistentDomain(forName: suiteName) }

        // Unconfigured models resolve to their own variant's recommendation.
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: qwen4, defaults: defaults, physicalMemoryBytes: 24 * gib) == 64)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: inkling, defaults: defaults, physicalMemoryBytes: 24 * gib) == 32)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: inkling, defaults: defaults, physicalMemoryBytes: 32 * gib) == 64)

        // Per-model isolation: changing Qwen4 to 32 does not clobber Inkling 2.
        MLXStreamedInstall.setExpertCacheSlots(
            32, for: qwen4, defaults: defaults, physicalMemoryBytes: 36 * gib)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: qwen4, defaults: defaults, physicalMemoryBytes: 36 * gib) == 32)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: inkling, defaults: defaults, physicalMemoryBytes: 36 * gib) == 64)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: inkling, defaults: defaults, physicalMemoryBytes: 24 * gib) == 32)

        // applyRecommendedSettingsIfUnconfigured seeds once and stays idempotent.
        let idempotentSuite = "MLXChatTests.MLXStreamedIdempotent.\(UUID().uuidString)"
        let idempotentDefaults = try #require(UserDefaults(suiteName: idempotentSuite))
        defer { idempotentDefaults.removePersistentDomain(forName: idempotentSuite) }

        #expect(!MLXStreamedInstall.hasConfiguredExpertCacheSlots(
            for: qwen4, defaults: idempotentDefaults))
        MLXStreamedInstall.applyRecommendedSettingsIfUnconfigured(
            for: qwen4, defaults: idempotentDefaults, physicalMemoryBytes: 36 * gib)
        #expect(MLXStreamedInstall.hasConfiguredExpertCacheSlots(
            for: qwen4, defaults: idempotentDefaults))
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: qwen4, defaults: idempotentDefaults, physicalMemoryBytes: 36 * gib) == 64)
        #expect(idempotentDefaults.dictionary(
            forKey: Keys.streamedModelContextTokensByModel)?[qwen4.modelID] == nil)

        MLXStreamedInstall.setExpertCacheSlots(
            32, for: qwen4, defaults: idempotentDefaults, physicalMemoryBytes: 36 * gib)
        MLXStreamedInstall.applyRecommendedSettingsIfUnconfigured(
            for: qwen4, defaults: idempotentDefaults, physicalMemoryBytes: 36 * gib)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: qwen4, defaults: idempotentDefaults, physicalMemoryBytes: 36 * gib) == 32)

        MLXStreamedInstall.applyRecommendedSettingsIfUnconfigured(
            for: inkling, defaults: idempotentDefaults, physicalMemoryBytes: 24 * gib)
        #expect(
            MLXStreamedInstall.currentExpertCacheSlots(
                for: inkling, defaults: idempotentDefaults, physicalMemoryBytes: 24 * gib) == 32)
        #expect(
            MLXStreamedInstall.currentContextTokens(
                for: inkling, defaults: idempotentDefaults, physicalMemoryBytes: 24 * gib) == 8_192)
        MLXStreamedInstall.setContextTokens(16_384, for: inkling, defaults: idempotentDefaults)
        MLXStreamedInstall.applyRecommendedSettingsIfUnconfigured(
            for: inkling, defaults: idempotentDefaults, physicalMemoryBytes: 24 * gib)
        #expect(
            MLXStreamedInstall.currentContextTokens(
                for: inkling, defaults: idempotentDefaults, physicalMemoryBytes: 24 * gib) == 16_384)

        // Slow-performance notices appear strictly below each variant's recommended slots.
        let qwenSlow = try #require(
            qwen4.slowPerformanceNotice(forSlots: 32, physicalMemoryBytes: 36 * gib))
        #expect(qwenSlow.contains("64-slot"))
        #expect(qwenSlow.contains(qwen4.displayName))
        #expect(qwen4.slowPerformanceNotice(forSlots: 64, physicalMemoryBytes: 36 * gib) == nil)
        #expect(qwen4.slowPerformanceNotice(forSlots: 128, physicalMemoryBytes: 36 * gib) == nil)

        let inklingSlow = try #require(
            inkling.slowPerformanceNotice(forSlots: 16, physicalMemoryBytes: 24 * gib))
        #expect(inklingSlow.contains("32-slot"))
        #expect(inklingSlow.contains(inkling.displayName))
        #expect(inkling.slowPerformanceNotice(forSlots: 32, physicalMemoryBytes: 24 * gib) == nil)
        #expect(inkling.slowPerformanceNotice(forSlots: 64, physicalMemoryBytes: 24 * gib) == nil)
    }
}
