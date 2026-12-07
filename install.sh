#!/bin/sh
# DeepHoard installer for macOS and Linux. Nothing has to be installed beforehand (no Python, no git).
#
#   curl -fsSL https://raw.githubusercontent.com/DenisGradov/DeepHoard/main/install.sh | sh
#
# What it does: downloads the program into ~/DeepHoard, puts the package manager uv beside it (bin/uv; uv fetches
# Python 3.12 by itself), makes a "DeepHoard" application (macOS: ~/Applications/DeepHoard.app; Linux: an entry in
# the applications menu and on the desktop) and starts the program. The program's own first-run page downloads the
# rest (about 8 GB). Run again to update: the code is replaced, the environments, models and searches are kept.
# Started from inside a copy of the repository (start.sh / start.command do that), it only fetches uv into that copy.
# Settings (environment): DEEPHOARD_DIR (where to install), DEEPHOARD_SOURCE (a .tar.gz of the repository, path or
# URL), DEEPHOARD_NO_SHORTCUT=1, DEEPHOARD_NO_START=1.
set -eu
REPO=DenisGradov/DeepHoard
# uv, pinned: its version and the sha256 of each archive (from the .sha256 files of that release; docs/developers.md)
UV_VERSION=0.13.13
uv_sha256() {
    case "$1" in
        aarch64-apple-darwin)      echo 9e859ab62a9ad9a37ad8f33bb6982fd1529f1d6cd166355b77eb30fec703a5e5 ;;
        x86_64-apple-darwin)       echo 3d03adbdd9f943190a6cc21042396d084f5389a2f2fdeea947616ed8f39d90f5 ;;
        x86_64-unknown-linux-gnu)  echo f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9 ;;
        aarch64-unknown-linux-gnu) echo 0fde2c32458c8679c6abfd391a99a3c313527d777859ac2331aa9882bff0aa9e ;;
    esac
}

fetch() {  # fetch <url> <file>
    if command -v curl >/dev/null 2>&1; then curl -fsSL "$1" -o "$2"
    elif command -v wget >/dev/null 2>&1; then wget -q "$1" -O "$2"
    else echo "DeepHoard: curl or wget is needed" >&2; exit 1; fi
}

here=""
case "$0" in *install.sh) here=$(cd "$(dirname "$0")" && pwd) ;; esac
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

if [ -n "$here" ] && [ -f "$here/start.py" ] && [ -z "${DEEPHOARD_DIR:-}" ] && [ -z "${DEEPHOARD_SOURCE:-}" ]; then
    root=$here
else
    root=${DEEPHOARD_DIR:-$HOME/DeepHoard}
    mkdir -p "$root"
    src=${DEEPHOARD_SOURCE:-https://github.com/$REPO/archive/refs/heads/main.tar.gz}
    if [ -f "$src" ]; then cp "$src" "$tmp/src.tar.gz"
    else echo "DeepHoard: downloading the program..."; fetch "$src" "$tmp/src.tar.gz"; fi
    tar -xzf "$tmp/src.tar.gz" -C "$root" --strip-components=1
    [ -f "$root/start.py" ] || { echo "DeepHoard: the archive does not hold DeepHoard (no start.py)" >&2; exit 1; }
fi

# a Mac with an Apple chip, also when this shell runs through Rosetta (an Intel terminal reports x86_64)
arch=$(uname -m)
if [ "$(uname -s)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ]; then
    arch=arm64
    # an Intel uv from an earlier start would install Intel Python, and the models have no Intel build for macOS
    if [ -x "$root/bin/uv" ] && ! file "$root/bin/uv" | grep -q arm64; then rm -f "$root/bin/uv"; fi
fi
if [ ! -x "$root/bin/uv" ]; then
    case "$(uname -s)-$arch" in
        Darwin-arm64)               triple=aarch64-apple-darwin ;;
        Darwin-x86_64)              triple=x86_64-apple-darwin ;;
        Linux-x86_64|Linux-amd64)   triple=x86_64-unknown-linux-gnu ;;
        Linux-aarch64|Linux-arm64)  triple=aarch64-unknown-linux-gnu ;;
        *) echo "DeepHoard: this system is not supported: $(uname -s) $arch" >&2; exit 1 ;;
    esac
    echo "DeepHoard: downloading the package manager (uv)..."
    fetch "https://github.com/astral-sh/uv/releases/download/$UV_VERSION/uv-$triple.tar.gz" "$tmp/uv.tar.gz"
    sum=$( (sha256sum "$tmp/uv.tar.gz" 2>/dev/null || shasum -a 256 "$tmp/uv.tar.gz" 2>/dev/null) | cut -d' ' -f1)
    if [ -z "$sum" ]; then
        echo "DeepHoard: cannot check the download: neither sha256sum nor shasum is on this system." >&2
        exit 1
    fi
    if [ "$sum" != "$(uv_sha256 "$triple")" ]; then
        echo "DeepHoard: the downloaded uv $UV_VERSION does not match its checksum; not installing it. Try again later." >&2
        exit 1
    fi
    mkdir -p "$root/bin" "$tmp/uv"
    tar -xzf "$tmp/uv.tar.gz" -C "$tmp/uv" --strip-components=1
    cp "$tmp/uv/uv" "$root/bin/uv"
    chmod +x "$root/bin/uv"
fi
chmod +x "$root/start.sh" "$root/start.command" 2>/dev/null || true

if [ "$(uname -s)" = Linux ] && [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then DEEPHOARD_NO_SHORTCUT=1; fi
if [ -z "${DEEPHOARD_NO_SHORTCUT:-}" ]; then
    if [ "$(uname -s)" = Darwin ]; then
        app="$HOME/Applications/DeepHoard.app"
        mkdir -p "$app/Contents/MacOS"
        cat > "$app/Contents/MacOS/DeepHoard" <<EOF
#!/bin/sh
exec "$root/start.sh" >>"$root/app.log" 2>&1
EOF
        chmod +x "$app/Contents/MacOS/DeepHoard"
        # the bundle only starts the program (LSUIElement: no icon of its own in the Dock); the window is a process
        # of its own and shows the DeepHoard icon there
        mkdir -p "$app/Contents/Resources"
        cp "$root/deephoard/icon.icns" "$app/Contents/Resources/icon.icns" 2>/dev/null || true
        touch "$app"
        cat > "$app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>DeepHoard</string>
<key>CFBundleExecutable</key><string>DeepHoard</string>
<key>CFBundleIdentifier</key><string>io.github.denisgradov.deephoard</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleIconFile</key><string>icon</string>
<key>LSUIElement</key><true/>
<key>LSAppNapIsDisabled</key><true/>
<key>LSArchitecturePriority</key><array><string>arm64</string><string>x86_64</string></array>
</dict></plist>
EOF
        echo "DeepHoard: the application is in ~/Applications (Launchpad / Spotlight: DeepHoard)."
    else
        entry="[Desktop Entry]
Type=Application
Name=DeepHoard
Comment=Surname search in scanned parish registers
Exec=\"$root/start.sh\"
Icon=$root/deephoard/icon.png
Terminal=false
Categories=Education;Office;"
        mkdir -p "$HOME/.local/share/applications"
        printf '%s\n' "$entry" > "$HOME/.local/share/applications/deephoard.desktop"
        desk=$(command -v xdg-user-dir >/dev/null 2>&1 && xdg-user-dir DESKTOP || echo "$HOME/Desktop")
        if [ -d "$desk" ]; then
            printf '%s\n' "$entry" > "$desk/deephoard.desktop"
            chmod +x "$desk/deephoard.desktop"
            # GNOME starts a desktop file only when it is marked as trusted
            gio set "$desk/deephoard.desktop" metadata::trusted true 2>/dev/null || true
        fi
        echo "DeepHoard: 'DeepHoard' is in the applications menu and on the desktop."
    fi
fi
echo "DeepHoard is in $root"
if [ -z "${DEEPHOARD_NO_START:-}" ]; then
    echo "DeepHoard: starting..."
    if [ "$(uname -s)" = Darwin ] && [ -z "${DEEPHOARD_NO_SHORTCUT:-}" ]; then open "$HOME/Applications/DeepHoard.app" || echo "DeepHoard: start it with:  $root/start.sh"
    elif [ "$(uname -s)" = Linux ] && [ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then
        # a machine without a screen: nothing to open; the program prints how to reach its page
        echo "DeepHoard: no screen here. Start it with:  $root/start.sh"
    else nohup "$root/start.sh" >>"$root/app.log" 2>&1 & fi
fi
