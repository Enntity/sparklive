// swift-tools-version: 5.9
// SPDX-License-Identifier: Apache-2.0
import PackageDescription

let package = Package(
    name: "SparkLiveMac",
    platforms: [.macOS(.v14)],
    products: [
        .executable(name: "SparkLiveMac", targets: ["SparkLiveMac"]),
    ],
    targets: [
        .executableTarget(
            name: "SparkLiveMac",
            path: "Sources/SparkLiveMac"
        ),
    ]
)
