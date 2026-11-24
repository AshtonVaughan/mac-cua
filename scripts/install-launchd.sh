#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PLIST_DIR="$HOME/Library/LaunchAgents"
PLIST_PATH="$PLIST_DIR/com.maccua.daemon.plist"
LOG_DIR="$HOME/.mac-cua/logs"
CMD="${1:-install}"

case "$CMD" in
  install)
    mkdir -p "$PLIST_DIR" "$LOG_DIR"
    cat > "$PLIST_PATH" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.maccua.daemon</string>
    <key>ProgramArguments</key>
    <array>
        <string>${PROJ_DIR}/bin/mac-cua-daemon</string>
        <string>--socket</string>
        <string>/tmp/mac-cua.sock</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <dict>
        <key>SuccessfulExit</key>
        <false/>
    </dict>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/daemon.out.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/daemon.err.log</string>
</dict>
</plist>
EOF
    launchctl bootout "gui/$(id -u)" "$PLIST_PATH" 2>/dev/null || true
    launchctl bootstrap "gui/$(id -u)" "$PLIST_PATH"
    echo "Installed and started com.maccua.daemon ($PLIST_PATH)"
    echo "Note: For launchd login auto-start, ensure '${PROJ_DIR}/bin/mac-cua-daemon' is enabled in:"
    echo "  System Settings -> Privacy & Security -> Accessibility & Screen Recording"
    ;;
  uninstall)
    launchctl bootout "gui/$(id -u)" "$PLIST_PATH" 2>/dev/null || true
    rm -f "$PLIST_PATH"
    echo "Uninstalled com.maccua.daemon"
    ;;
  status)
    if [[ -f "$PLIST_PATH" ]]; then
      echo "Plist installed: $PLIST_PATH"
      launchctl print "gui/$(id -u)/com.maccua.daemon" 2>/dev/null | head -n 15 || echo "Not currently loaded in launchd"
    else
      echo "Not installed ($PLIST_PATH missing)"
    fi
    ;;
  *)
    echo "Usage: $0 <install|uninstall|status>" >&2
    exit 2
    ;;
esac
