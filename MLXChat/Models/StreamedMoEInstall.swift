import Foundation
import TurboFieldfare

enum StreamedMoEArchitecture: String, Hashable, Sendable {
    case gemma4
    case qwen36
    case lfm2moe
    case flint

    var expectedArchitecture: ArchConfig {
        switch self {
        case .gemma4: .gemma4_26B_A4B
        case .qwen36: .qwen36_35B_A3B
        case .lfm2moe: .lfm25_24B_A2B
        case .flint: .flint_40B_A2_5B
        }
    }

    /// LFM2 and Flint do not have a prompt switch to disable thinking.
    var thinkingIsOptional: Bool { self != .lfm2moe && self != .flint }

    /// RAM one expert-cache slot takes once filled: one packed expert in every
    /// routed layer of the pinned checkpoint. LFM2.5's experts are three
    /// times Flint's, so the same slot count costs three times the RAM.
    var expertCacheBytesPerSlot: UInt64 {
        switch self {
        case .gemma4: 30 * 3_358_720
        case .qwen36: 40 * 1_769_472
        case .lfm2moe: 38 * 5_308_416
        case .flint: 47 * 1_769_472
        }
    }
}

struct StreamedMoEVariant: Identifiable, Hashable, Sendable {
    let modelID: String
    let sourceRepoID: String
    let sourceRevision: String
    let displayName: String
    let quantLabel: String
    let helperModelArgument: String
    let managedDirectoryName: String
    let approximateDownloadBytes: UInt64
    let architecture: StreamedMoEArchitecture

    var id: String { modelID }

    var managedDirectory: URL {
        ModelStore.modelsRoot.appendingPathComponent(
            managedDirectoryName,
            isDirectory: true)
    }

    var managedInstallPaths: StreamedModelInstallPaths {
        StreamedModelInstallPaths(finalDirectory: managedDirectory)
    }

    /// Every app-owned artifact created by the resumable installer. Sidecars
    /// come first so the registered payload stays intact if moving one fails.
    /// Gemma rows also list the vision companion and its resume files.
    var managedInstallArtifactURLs: [URL] {
        let text = managedInstallPaths
        guard architecture == .gemma4,
              let companion = try? VisionPackLocation.companionURL(
                forTextModel: managedDirectory) else {
            return text.removableArtifacts
        }
        let vision = StreamedModelInstallPaths(finalDirectory: companion)
        return [
            text.checkpointFile,
            text.partialDirectory,
            vision.checkpointFile,
            vision.partialDirectory,
            text.finalDirectory,
            vision.finalDirectory,
        ]
    }

    var companionDirectory: URL? {
        guard architecture == .gemma4 else { return nil }
        return try? VisionPackLocation.companionURL(forTextModel: managedDirectory)
    }

    var needsVisionCompanion: Bool {
        architecture == .gemma4
            && !VisionPackLocation.packLooksPresent(beside: managedDirectory)
    }

    func recommendedExpertCacheSlots(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        let gib: UInt64 = 1_073_741_824
        switch architecture {
        case .gemma4:
            if physicalMemoryBytes >= 24 * gib { return 32 }
            if physicalMemoryBytes >= 16 * gib { return 16 }
            return 8
        case .qwen36:
            if physicalMemoryBytes >= 24 * gib { return 32 }
            if physicalMemoryBytes >= 16 * gib { return 24 }
            return 16
        case .lfm2moe:
            if physicalMemoryBytes >= 32 * gib { return 24 }
            if physicalMemoryBytes >= 16 * gib { return 16 }
            return 8
        case .flint:
            if physicalMemoryBytes >= 24 * gib { return 32 }
            if physicalMemoryBytes >= 16 * gib { return 24 }
            return 16
        }
    }

    func recommendedContextTokens(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        physicalMemoryBytes >= 24 * 1_073_741_824 ? 8_192 : 4_096
    }

    func slowPerformanceNotice(
        forSlots slots: Int,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> String? {
        let recommended = recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes)
        guard slots < recommended else { return nil }
        return "Below the recommended \(recommended)-slot setting for \(displayName) — uses less RAM, but first-token time (TTFT) and reply speed may be slower due to extra SSD reads."
    }
}

/// The final payload and resumable sidecars for one app-managed install.
/// Installer and removal code share this type so their path rules cannot drift.
struct StreamedModelInstallPaths: Equatable, Sendable {
    let finalDirectory: URL

    var checkpointFile: URL {
        URL(fileURLWithPath: finalDirectory.path + ".resume.json")
    }

    var partialDirectory: URL {
        URL(fileURLWithPath: finalDirectory.path + ".partial", isDirectory: true)
    }

    var removableArtifacts: [URL] {
        [checkpointFile, partialDirectory, finalDirectory]
    }
}

/// Memory and SSD-I/O balance for the TurboFieldfare backend. These settings
/// apply only to streamed MoE models; standard MLX models never read them.
struct StreamedMoERuntimeSettings: Equatable, Sendable {
    static let allowedContextTokens = [4_096, 8_192, 16_384, 32_768]
    static let allowedExpertCacheSlots = RuntimeConfiguration.allowedExpertCacheSlots

    let contextTokens: Int
    let expertCacheSlots: Int

    init(contextTokens: Int, expertCacheSlots: Int) {
        self.contextTokens = Self.allowedContextTokens.contains(contextTokens)
            ? contextTokens : Keys.Defaults.streamedModelContextTokens
        self.expertCacheSlots = Self.allowedExpertCacheSlots.contains(expertCacheSlots)
            ? expertCacheSlots : Keys.Defaults.streamedModelExpertCacheSlots
    }

    static func current(defaults: UserDefaults = .standard) -> Self {
        let contextTokens = defaults.object(forKey: Keys.streamedModelContextTokens) as? Int
            ?? Keys.Defaults.streamedModelContextTokens
        let expertCacheSlots = defaults.object(
            forKey: Keys.streamedModelExpertCacheSlots) as? Int
            ?? Keys.Defaults.streamedModelExpertCacheSlots
        return Self(
            contextTokens: contextTokens,
            expertCacheSlots: expertCacheSlots)
    }

    private static func savedInt(
        forModelID modelID: String,
        key: String,
        defaults: UserDefaults
    ) -> Int? {
        guard let dict = defaults.dictionary(forKey: key),
              let raw = dict[modelID],
              !(raw is Bool) else { return nil }
        if let intValue = raw as? Int { return intValue }
        if let number = raw as? NSNumber { return number.intValue }
        return nil
    }

    static func current(
        for variant: StreamedMoEVariant?,
        defaults: UserDefaults = .standard,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Self {
        guard let variant else { return current(defaults: defaults) }
        let contextTokens: Int
        if let saved = savedInt(
            forModelID: variant.modelID,
            key: Keys.streamedModelContextTokensByModel,
            defaults: defaults),
           allowedContextTokens.contains(saved)
        {
            contextTokens = saved
        } else if let legacy = defaults.object(forKey: Keys.streamedModelContextTokens) as? Int,
                  allowedContextTokens.contains(legacy)
        {
            contextTokens = legacy
        } else {
            contextTokens = variant.recommendedContextTokens(
                physicalMemoryBytes: physicalMemoryBytes)
        }

        let expertCacheSlots: Int
        if let saved = savedInt(
            forModelID: variant.modelID,
            key: Keys.streamedModelExpertCacheSlotsByModel,
            defaults: defaults),
           allowedExpertCacheSlots.contains(saved)
        {
            expertCacheSlots = saved
        } else if let legacy = defaults.object(forKey: Keys.streamedModelExpertCacheSlots) as? Int,
                  allowedExpertCacheSlots.contains(legacy)
        {
            expertCacheSlots = legacy
        } else {
            expertCacheSlots = variant.recommendedExpertCacheSlots(
                physicalMemoryBytes: physicalMemoryBytes)
        }

        return Self(
            contextTokens: contextTokens,
            expertCacheSlots: expertCacheSlots)
    }

    static func setContextTokens(
        _ tokens: Int,
        for modelID: String,
        defaults: UserDefaults = .standard
    ) {
        let valid = allowedContextTokens.contains(tokens)
            ? tokens : Keys.Defaults.streamedModelContextTokens
        var dict = defaults.dictionary(forKey: Keys.streamedModelContextTokensByModel) ?? [:]
        dict[modelID] = valid
        defaults.set(dict, forKey: Keys.streamedModelContextTokensByModel)
    }

    static func setExpertCacheSlots(
        _ slots: Int,
        for variant: StreamedMoEVariant,
        defaults: UserDefaults = .standard
    ) {
        let valid = allowedExpertCacheSlots.contains(slots)
            ? slots : Keys.Defaults.streamedModelExpertCacheSlots
        var dict = defaults.dictionary(forKey: Keys.streamedModelExpertCacheSlotsByModel) ?? [:]
        dict[variant.modelID] = valid
        defaults.set(dict, forKey: Keys.streamedModelExpertCacheSlotsByModel)
    }

    static func hasConfiguredSettings(
        for variant: StreamedMoEVariant,
        defaults: UserDefaults = .standard
    ) -> Bool {
        savedInt(
            forModelID: variant.modelID,
            key: Keys.streamedModelExpertCacheSlotsByModel,
            defaults: defaults) != nil
            && savedInt(
                forModelID: variant.modelID,
                key: Keys.streamedModelContextTokensByModel,
                defaults: defaults) != nil
    }

    static func applyRecommendedSettingsIfUnconfigured(
        for variant: StreamedMoEVariant,
        defaults: UserDefaults = .standard,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) {
        if savedInt(
            forModelID: variant.modelID,
            key: Keys.streamedModelExpertCacheSlotsByModel,
            defaults: defaults) == nil
        {
            setExpertCacheSlots(
                variant.recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes),
                for: variant,
                defaults: defaults)
        }
        if savedInt(
            forModelID: variant.modelID,
            key: Keys.streamedModelContextTokensByModel,
            defaults: defaults) == nil
        {
            setContextTokens(
                variant.recommendedContextTokens(physicalMemoryBytes: physicalMemoryBytes),
                for: variant.modelID,
                defaults: defaults)
        }
    }
}

/// Model-specific pins for each checkpoint supported by the SSD-streamed
/// backend. Each ordinary MLX model keeps a separate app-local streamed
/// identity, install directory, receipt, and resumable checkpoint.
enum StreamedMoEInstall {
    static let standard = StreamedMoEVariant(
        modelID: "streamed-moe/gemma-4-26b-a4b-it-4bit",
        sourceRepoID: "mlx-community/gemma-4-26b-a4b-it-4bit",
        sourceRevision: "0d77464eeb233a2da68ebf9d7dc4edaac7db956d",
        displayName: "Gemma 4 26B A4B",
        quantLabel: "4-bit · SSD",
        helperModelArgument: "gemma4",
        managedDirectoryName: "Gemma4-26B-A4B.gturbo",
        approximateDownloadBytes: 14_620_479_420,
        architecture: .gemma4)

    static let qat = StreamedMoEVariant(
        modelID: "streamed-moe/gemma-4-26b-a4b-it-qat-4bit",
        sourceRepoID: "mlx-community/gemma-4-26B-A4B-it-qat-4bit",
        sourceRevision: "0e3cbab38ce568cf6e23543010d08d03b731910c",
        displayName: "Gemma 4 26B A4B QAT",
        quantLabel: "QAT 4-bit · SSD",
        helperModelArgument: "gemma4-qat",
        managedDirectoryName: "Gemma4-26B-A4B-QAT.gturbo",
        approximateDownloadBytes: 14_952_958_284,
        architecture: .gemma4)

    static let qwen36 = StreamedMoEVariant(
        modelID: "streamed-moe/qwen3.6-35b-a3b-4bit",
        sourceRepoID: "mlx-community/Qwen3.6-35B-A3B-4bit",
        sourceRevision: "38740b847e4cb78f352aba30aa41c76e08e6eb46",
        displayName: "Qwen3.6 35B A3B",
        quantLabel: "4-bit · SSD",
        helperModelArgument: "qwen36",
        managedDirectoryName: "Qwen3.6-35B-A3B.gturbo",
        approximateDownloadBytes: 19_529_025_048,
        architecture: .qwen36)

    static let ornith15 = StreamedMoEVariant(
        modelID: "streamed-moe/ornith-1.5-35b-a3b-4bit",
        sourceRepoID: "ornith-ai/Ornith-1.5-35B-A3B-MLX-4bit",
        sourceRevision: "19504d912fa8fc7622bf6b1de3db5d5d890b1f02",
        displayName: "Ornith 1.5 35B A3B",
        quantLabel: "4-bit · SSD",
        helperModelArgument: "ornith15",
        managedDirectoryName: "Ornith-1.5-35B-A3B.gturbo",
        approximateDownloadBytes: 19_528_808_680,
        architecture: .qwen36)

    static let lfm25 = StreamedMoEVariant(
        modelID: "streamed-moe/lfm2.5-24b-a2b-4bit",
        sourceRepoID: "LiquidAI/LFM2.5-24B-A2B-MLX-4bit",
        sourceRevision: "667408d494bde191c2cb9dd4f4549827816b9275",
        displayName: "LFM2.5 24B A2B",
        quantLabel: "4-bit · SSD",
        helperModelArgument: "lfm25",
        managedDirectoryName: "LFM2.5-24B-A2B.gturbo",
        approximateDownloadBytes: 13_585_182_789,
        architecture: .lfm2moe)

    static let flint = StreamedMoEVariant(
        modelID: "streamed-moe/flint-40b-a2.5b-4bit",
        sourceRepoID: "RecursiveSI/flint-int4",
        sourceRevision: "3b93f9053b530488405ae9fca51d4900d6ce21f0",
        displayName: "Flint 40B A2.5B",
        quantLabel: "4-bit · SSD",
        helperModelArgument: "flint",
        managedDirectoryName: "Flint-40B-A2.5B.gturbo",
        approximateDownloadBytes: 22_579_791_728,
        architecture: .flint)

    static let variants = [standard, qat, qwen36, ornith15, lfm25, flint]

    /// Bookmark key used by the first streamed-MoE build, before the streamed
    /// install received its own app-local identity.
    static let legacyModelID = standard.sourceRepoID

    static var runtimeContextTokens: Int {
        StreamedMoERuntimeSettings.current().contextTokens
    }

    static func supportsSSDStreaming(sourceModelID: String) -> Bool {
        variant(forSourceModelID: sourceModelID) != nil
    }

    static func variant(forSourceModelID id: String) -> StreamedMoEVariant? {
        variants.first { $0.sourceRepoID.caseInsensitiveCompare(id) == .orderedSame }
    }

    static func variant(forStreamedModelID id: String) -> StreamedMoEVariant? {
        variants.first { $0.modelID == id }
    }

    /// Source payload of the Gemma vision companion, plus a small allowance
    /// for `processor_config.json`, `manifest.json`, and the receipt.
    static let approximateVisionCompanionBytes: UInt64 = 1_140_925_536 + 262_144

    static func visionCompanionLooksPresent(beside directory: URL) -> Bool {
        VisionPackLocation.packLooksPresent(beside: directory)
    }

    /// Gemma SSD installs report vision only when a companion pack is on disk
    /// next to the text `.gturbo`. Qwen and Ornith streamed installs stay text-only.
    static func applyingVisionPackPresence(
        to model: CatalogModel,
        directory: URL?
    ) -> CatalogModel {
        guard let variant = variant(forStreamedModelID: model.id),
              variant.architecture == .gemma4,
              let directory,
              VisionPackLocation.packLooksPresent(beside: directory) else {
            return model
        }
        return model.withSupportsVision(true)
    }

    static let requiredTokenizerPaths = [
        "tokenizer/config.json",
        "tokenizer/tokenizer.json",
        "tokenizer/tokenizer_config.json",
    ]

    private static func missingRelativePaths(
        _ relativePaths: [String],
        at directory: URL,
        fileManager: FileManager = .default
    ) -> [String] {
        relativePaths.filter {
            !fileManager.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
    }

    static func validationError(
        at directory: URL,
        for variant: StreamedMoEVariant,
        fileManager: FileManager = .default
    ) -> String? {
        var isDirectory: ObjCBool = false
        guard fileManager.fileExists(atPath: directory.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            return "Choose a completed .gturbo model directory."
        }
        do {
            let manifest = try ManifestReader.load(
                directoryURL: directory,
                expecting: variant.architecture.expectedArchitecture)
            let receipt = try VerifiedInstallReceiptReader.load(directoryURL: directory)
            guard let sourceRepoID = receipt.sourceRepoID,
                  sourceRepoID.caseInsensitiveCompare(variant.sourceRepoID) == .orderedSame,
                  receipt.sourceRevision == variant.sourceRevision else {
                return "This .gturbo directory was not built from MLX Chat’s pinned \(variant.displayName) checkpoint."
            }
            let manifestSHA = try Sha256Verifier.hashFile(
                at: directory.appendingPathComponent("manifest.json"))
            try VerifiedInstallReceiptReader.validateManifestBinding(
                receipt,
                directoryURL: directory,
                manifestSha256: manifestSHA)
            let requiredPaths = manifest.files.keys.sorted() + requiredTokenizerPaths
            let missing = missingRelativePaths(
                requiredPaths,
                at: directory,
                fileManager: fileManager)
            guard missing.isEmpty else {
                let preview = missing.prefix(3).joined(separator: ", ")
                let remainder = missing.count > 3 ? " and \(missing.count - 3) more" : ""
                return "This .gturbo install is incomplete. Missing \(preview)\(remainder)."
            }
        } catch {
            return "This .gturbo install is invalid: \(String(describing: error))"
        }
        return nil
    }
}
