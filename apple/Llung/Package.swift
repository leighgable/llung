// swift-tools-version: 5.9
// Llung: the SwiftUI app on the Rust core.
//
// `LlungUI` holds the app model and every view and builds for macOS
// and iOS. `Llung` is the macOS executable; `scripts/build-macos-app.sh`
// wraps it in `Llung.app`. Build `../LlungKit` first
// (`scripts/build-xcframework.sh`).

import PackageDescription

let package = Package(
    name: "Llung",
    platforms: [
        .macOS(.v14),
        .iOS(.v17),
    ],
    products: [
        .library(name: "LlungUI", targets: ["LlungUI"]),
        .executable(name: "Llung", targets: ["Llung"]),
    ],
    dependencies: [
        .package(path: "../LlungKit"),
    ],
    targets: [
        .target(
            name: "LlungUI",
            dependencies: [.product(name: "LlungKit", package: "LlungKit")],
            path: "Sources/LlungUI"
        ),
        .executableTarget(
            name: "Llung",
            dependencies: ["LlungUI"],
            path: "Sources/Llung"
        ),
        .testTarget(
            name: "LlungUITests",
            dependencies: ["LlungUI"],
            path: "Tests/LlungUITests"
        ),
    ]
)
