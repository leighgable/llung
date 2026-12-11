import CoreGraphics
import Foundation
import ImageIO
import Observation

/// Decoded images from the core's media cache, by content id.
@MainActor
@Observable
public final class ImageStore {
    /// Images loaded so far.
    public private(set) var images: [String: CGImage] = [:]

    /// Ids asked for and not found or not decodable. `invalidate`
    /// clears an id so it is asked for again.
    @ObservationIgnored private var missing: Set<String> = []
    @ObservationIgnored private var loading: Set<String> = []
    @ObservationIgnored private var fetch: (@Sendable (String) -> Data?)?

    public init() {}

    /// Set where image bytes come from. The closure runs off the main
    /// thread.
    public func connect(_ fetch: @escaping @Sendable (String) -> Data?) {
        self.fetch = fetch
    }

    /// Load `cid` unless it is loaded, loading, or known to be missing.
    public func load(_ cid: String) async {
        guard let fetch, images[cid] == nil, !missing.contains(cid), !loading.contains(cid) else { return }
        loading.insert(cid)
        let image = await Task.detached(priority: .utility) { () -> CGImage? in
            guard let data = fetch(cid) else { return nil }
            return Self.decode(data)
        }.value
        loading.remove(cid)
        if let image {
            images[cid] = image
        } else {
            missing.insert(cid)
        }
    }

    /// The cache now holds `cid`: load it if a view asked for it before.
    public func invalidate(_ cid: String) {
        guard missing.remove(cid) != nil else { return }
        Task { await load(cid) }
    }

    /// Decode image bytes, downsampled so the longer side is at most
    /// 1600 pixels.
    nonisolated static func decode(_ data: Data) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 1600,
        ]
        return CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
    }
}
