import Foundation

struct MLXStreamedVariant: Identifiable, Hashable, Sendable {
    let modelID: String
    let sourceModelID: String
    let displayName: String
    let quantLabel: String
    let approximateDownloadBytes: UInt64
    let expertCount: Int
    let topK: Int
    let coreStart: Int
    let coreEnd: Int
    let expertBytesPerLayer: [UInt64]
    /// True when the streamed runtime enforces the 4K–32K fixed context cap.
    /// False for architectures whose attention cache cannot rotate (e.g. Qwen4 QSA).
    let supportsFixedContextCap: Bool
    /// Approximate resident non-expert core RAM excluding expert slots and lazy vision.
    let residentCoreBytes: UInt64
    /// Vision tower weight bytes loaded lazily on first image attachment (0 if eager).
    let lazyVisionBytes: UInt64

    var id: String { modelID }

    var allowedExpertCacheSlots: [Int] {
        expertCount >= 256 ? [8, 16, 32, 64, 128, 256] : [8, 16, 32, 64, 128]
    }

    func recommendedExpertCacheSlots(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        let gib: UInt64 = 1_073_741_824
        if expertCount >= 256 {
            if physicalMemoryBytes >= 24 * gib { return 64 }
            if physicalMemoryBytes >= 16 * gib { return 32 }
            return 16
        }
        let base = MLXStreamedInstall.recommendedExpertCacheSlots(
            physicalMemoryBytes: physicalMemoryBytes)
        if allowedExpertCacheSlots.contains(base) { return base }
        if let maxAllowed = allowedExpertCacheSlots.last, base > maxAllowed {
            return maxAllowed
        }
        return allowedExpertCacheSlots.first ?? base
    }

    func recommendedContextTokens(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        physicalMemoryBytes >= 24 * 1_073_741_824 ? 8_192 : 4_096
    }

    func clampedExpertCacheSlots(
        _ slots: Int,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        if allowedExpertCacheSlots.contains(slots) { return slots }
        if let maxAllowed = allowedExpertCacheSlots.last, slots > maxAllowed {
            return maxAllowed
        }
        return recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes)
    }

    func slowPerformanceNotice(
        forSlots slots: Int,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> String? {
        let recommended = recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes)
        guard slots < recommended else { return nil }
        return "Below the recommended \(recommended)-slot setting for \(displayName) — uses less RAM, but first-token time (TTFT) and reply speed may be slower due to extra SSD reads."
    }

    /// Exact slot-cache memory footprint once all assigned slots across every layer are filled.
    func expertCacheBytes(
        forSlots slots: Int,
        loopWeighted: Bool = Inkling2StreamingConfig.defaultLoopWeightedSlots
    ) -> UInt64 {
        let hasLoopCore = coreStart > 0 || coreEnd < expertBytesPerLayer.count
        let effectiveLoopWeighted = loopWeighted && hasLoopCore && slots < expertCount
        var total: UInt64 = 0
        for (layer, perExpert) in expertBytesPerLayer.enumerated() {
            let isCore = (coreStart ..< coreEnd).contains(layer)
            let raw = (effectiveLoopWeighted && !isCore) ? (slots / 2) : slots
            let assigned = max(topK, min(raw, expertCount))
            total += UInt64(assigned) * perExpert
        }
        return total
    }
}

/// Curated MLX checkpoints that also support direct on-demand SSD expert streaming
/// from the same downloaded safetensors files (no separate `.gturbo` repack).
enum MLXStreamedInstall {
    static let allowedExpertCacheSlots = [8, 16, 32, 64, 128]

    private static let inkling2MiniNVFP4ExpertBytes: UInt64 = 4_478_976
    private static let inkling2MiniMXFP8ExpertBytes: UInt64 = 8_211_456

    static func recommendedExpertCacheSlots(
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        if physicalMemoryBytes >= 64 * 1_073_741_824 { return 128 }
        if physicalMemoryBytes >= 32 * 1_073_741_824 { return 64 }
        if physicalMemoryBytes >= 24 * 1_073_741_824 { return 32 }
        if physicalMemoryBytes >= 16 * 1_073_741_824 { return 16 }
        return 8
    }

    static func currentExpertCacheSlots(
        defaults: UserDefaults = .standard,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        if let saved = defaults.object(forKey: Keys.mlxStreamedExpertCacheSlots) as? Int,
           allowedExpertCacheSlots.contains(saved)
        {
            return saved
        }
        return recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes)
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

    static func currentExpertCacheSlots(
        for variant: MLXStreamedVariant?,
        defaults: UserDefaults = .standard,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        if let variant,
           let saved = savedInt(
               forModelID: variant.modelID,
               key: Keys.mlxStreamedExpertCacheSlotsByModel,
               defaults: defaults)
        {
            return variant.clampedExpertCacheSlots(
                saved, physicalMemoryBytes: physicalMemoryBytes)
        }
        if let legacy = defaults.object(forKey: Keys.mlxStreamedExpertCacheSlots) as? Int {
            if let variant {
                return variant.clampedExpertCacheSlots(
                    legacy, physicalMemoryBytes: physicalMemoryBytes)
            }
            if allowedExpertCacheSlots.contains(legacy) {
                return legacy
            }
            if let maxAllowed = allowedExpertCacheSlots.last, legacy > maxAllowed {
                return maxAllowed
            }
        }
        return variant?.recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes)
            ?? recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes)
    }

    static func setExpertCacheSlots(
        _ slots: Int,
        for variant: MLXStreamedVariant,
        defaults: UserDefaults = .standard,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) {
        let clamped = variant.clampedExpertCacheSlots(
            slots, physicalMemoryBytes: physicalMemoryBytes)
        var dict = defaults.dictionary(forKey: Keys.mlxStreamedExpertCacheSlotsByModel) ?? [:]
        dict[variant.modelID] = clamped
        defaults.set(dict, forKey: Keys.mlxStreamedExpertCacheSlotsByModel)
    }

    static func hasConfiguredExpertCacheSlots(
        for variant: MLXStreamedVariant,
        defaults: UserDefaults = .standard
    ) -> Bool {
        savedInt(
            forModelID: variant.modelID,
            key: Keys.mlxStreamedExpertCacheSlotsByModel,
            defaults: defaults) != nil
    }

    static func currentContextTokens(
        for variant: MLXStreamedVariant,
        defaults: UserDefaults = .standard,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int {
        if let saved = savedInt(
            forModelID: variant.modelID,
            key: Keys.streamedModelContextTokensByModel,
            defaults: defaults),
           StreamedMoERuntimeSettings.allowedContextTokens.contains(saved)
        {
            return saved
        }
        if let legacy = defaults.object(forKey: Keys.streamedModelContextTokens) as? Int,
           StreamedMoERuntimeSettings.allowedContextTokens.contains(legacy)
        {
            return legacy
        }
        return variant.recommendedContextTokens(physicalMemoryBytes: physicalMemoryBytes)
    }

    static func setContextTokens(
        _ tokens: Int,
        for variant: MLXStreamedVariant,
        defaults: UserDefaults = .standard
    ) {
        StreamedMoERuntimeSettings.setContextTokens(
            tokens, for: variant.modelID, defaults: defaults)
    }

    static func applyRecommendedSettingsIfUnconfigured(
        for variant: MLXStreamedVariant,
        defaults: UserDefaults = .standard,
        physicalMemoryBytes: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) {
        if !hasConfiguredExpertCacheSlots(for: variant, defaults: defaults) {
            setExpertCacheSlots(
                variant.recommendedExpertCacheSlots(physicalMemoryBytes: physicalMemoryBytes),
                for: variant,
                defaults: defaults,
                physicalMemoryBytes: physicalMemoryBytes)
        }
        if variant.supportsFixedContextCap,
           savedInt(
               forModelID: variant.modelID,
               key: Keys.streamedModelContextTokensByModel,
               defaults: defaults) == nil
        {
            setContextTokens(
                variant.recommendedContextTokens(physicalMemoryBytes: physicalMemoryBytes),
                for: variant,
                defaults: defaults)
        }
    }

    static let inkling2Mini4Bit = MLXStreamedVariant(
        modelID: "mlx-streamed/inkling-2-mini-4bit",
        sourceModelID: "mlx-community/Inkling-2-Mini-4bit",
        displayName: "Inkling 2 Mini 4-bit",
        quantLabel: "4-bit · SSD",
        approximateDownloadBytes: 17_310_000_000,
        expertCount: 128,
        topK: 8,
        coreStart: 6,
        coreEnd: 18,
        expertBytesPerLayer: Array(repeating: inkling2MiniNVFP4ExpertBytes, count: 20)
            + Array(repeating: inkling2MiniMXFP8ExpertBytes, count: 4),
        supportsFixedContextCap: true,
        residentCoreBytes: 1_640_000_000,
        lazyVisionBytes: 0)

    static let qwen4_35B_A3B_4Bit = MLXStreamedVariant(
        modelID: "mlx-streamed/qwen4-35b-a3b-4bit",
        sourceModelID: "mlx-community/Qwen4-35B-A3B-4bit",
        displayName: "Qwen4 35B A3B",
        quantLabel: "4-bit · SSD",
        approximateDownloadBytes: 32_155_000_000,
        expertCount: 256,
        topK: 8,
        coreStart: 0,
        coreEnd: 40,
        expertBytesPerLayer: Array(repeating: 1_769_472, count: 40),
        supportsFixedContextCap: false,
        residentCoreBytes: 1_622_000_000,
        lazyVisionBytes: 893_000_000)

    static let variants = [inkling2Mini4Bit, qwen4_35B_A3B_4Bit]

    static func variant(forSourceModelID id: String) -> MLXStreamedVariant? {
        variants.first { $0.sourceModelID.caseInsensitiveCompare(id) == .orderedSame }
    }

    static func variant(forStreamedModelID id: String) -> MLXStreamedVariant? {
        variants.first { $0.modelID == id }
    }

    static func supportsSSDStreaming(sourceModelID: String) -> Bool {
        variant(forSourceModelID: sourceModelID) != nil
    }
}
