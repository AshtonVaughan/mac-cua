#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${PROJ_DIR}/bin"
APP_DIR="${BIN_DIR}/MacCUA.app"

mkdir -p "${BIN_DIR}" "${APP_DIR}/Contents/MacOS"

echo "==> Building mac-cua-daemon (Swift 6 / Apple Silicon)..."
swiftc -O \
  -framework Accelerate \
  -framework AppKit \
  -framework ApplicationServices \
  -framework CoreGraphics \
  -framework CoreImage \
  -framework CoreMedia \
  -framework CoreML \
  -framework Metal \
  -framework ScreenCaptureKit \
  -framework VideoToolbox \
  -framework Vision \
  "${PROJ_DIR}/daemon/mac-cua-daemon.swift" \
  -o "${BIN_DIR}/mac-cua-daemon"
codesign --force --sign - "${BIN_DIR}/mac-cua-daemon"

echo "==> Building MacCUA.app (macOS Liquid Glass Menu Bar Assistant)..."
cat > "${APP_DIR}/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>en</string>
    <key>CFBundleExecutable</key>
    <string>MacCUA</string>
    <key>CFBundleIdentifier</key>
    <string>com.maccua.assistant</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>MacCUA</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.2.0</string>
    <key>CFBundleVersion</key>
    <string>1</string>
    <key>LSMinimumSystemVersion</key>
    <string>26.0</string>
    <key>LSUIElement</key>
    <true/>
    <key>NSHighResolutionCapable</key>
    <true/>
</dict>
</plist>
EOF

swiftc -O \
  -framework AppKit \
  -framework SwiftUI \
  "${PROJ_DIR}/menubar/MacCUAMenuBar.swift" \
  -o "${APP_DIR}/Contents/MacOS/MacCUA"
codesign --force --deep --sign - "${APP_DIR}"

echo "==> Done:"
echo "  Daemon : ${BIN_DIR}/mac-cua-daemon"
echo "  MenuBar: ${APP_DIR}"
