import SwiftUI
#if os(macOS)
import AppKit
#else
import UIKit
#endif

enum Clipboard {
    static func copy(_ text: String) {
        #if os(macOS)
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        #else
        UIPasteboard.general.string = text
        #endif
    }
}

extension Font {
    static let chatMono = Font.system(.callout, design: .monospaced)
}

/// A file URL's path, with access to it opened when the URL is
/// security-scoped.
func pickedPath(_ url: URL) -> String {
    _ = url.startAccessingSecurityScopedResource()
    return url.path
}

/// A sender's picture: the cached avatar, else the name's initial on a
/// colour derived from the name.
struct AvatarView: View {
    @Environment(AppModel.self) private var model
    let senderId: String
    let name: String
    var size: CGFloat = 32

    var body: some View {
        let cid = model.avatarCid(for: senderId)
        Group {
            if let cid, let image = model.images.images[cid] {
                Image(decorative: image, scale: 1)
                    .resizable()
                    .aspectRatio(contentMode: .fill)
            } else {
                ZStack {
                    Self.colour(for: name)
                    Text(name.first.map { String($0).uppercased() } ?? "?")
                        .font(.system(size: size * 0.45, weight: .semibold))
                        .foregroundStyle(.white)
                }
            }
        }
        .frame(width: size, height: size)
        .clipShape(Circle())
        .task(id: cid) {
            if let cid { await model.images.load(cid) }
        }
        .accessibilityHidden(true)
    }

    static func colour(for name: String) -> Color {
        let sum = name.unicodeScalars.reduce(UInt32(7)) { ($0 &* 31) &+ $1.value }
        return Color(hue: Double(sum % 360) / 360, saturation: 0.45, brightness: 0.7)
    }
}

/// An image from the core's media cache, or a placeholder while the
/// cache does not hold it.
struct CachedImage: View {
    @Environment(AppModel.self) private var model
    let cid: String
    let label: String

    var body: some View {
        Group {
            if let image = model.images.images[cid] {
                Image(image, scale: 1, label: Text(label))
                    .resizable()
                    .aspectRatio(contentMode: .fit)
            } else {
                Label(label, systemImage: "photo")
                    .foregroundStyle(.secondary)
                    .padding(12)
                    .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))
            }
        }
        .task(id: cid) { await model.images.load(cid) }
    }
}
