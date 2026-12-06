#!/bin/sh
# DeepHoard: double-click (macOS: start.command, Linux: start.sh) or run from a terminal.
# Nothing has to be installed beforehand: the first start fetches the package manager uv into bin/ (install.sh);
# uv fetches Python 3.12 by itself. The program opens in its own window; closing that window stops it.
cd "$(dirname "$0")" || exit 1
if [ "$(uname -s)" = Darwin ] && [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] && [ -x bin/uv ] && ! file bin/uv | grep -q arm64; then
    rm -f bin/uv      # an Intel uv on a Mac with an Apple chip (left by a start through Rosetta): fetch the right one
fi
# the home folder is closed to this program (a sandbox): uv keeps its cache and its Python beside the program
if ! mkdir -p "$HOME/.cache/uv" 2>/dev/null || ! ( : > "$HOME/.cache/uv/.deephoard-probe" ) 2>/dev/null; then
    export UV_CACHE_DIR="$PWD/bin/uv-cache" UV_PYTHON_INSTALL_DIR="$PWD/bin/uv-python"
fi
rm -f "$HOME/.cache/uv/.deephoard-probe" 2>/dev/null
if [ ! -x bin/uv ]; then
    DEEPHOARD_NO_SHORTCUT=1 DEEPHOARD_NO_START=1 sh ./install.sh || { echo "DeepHoard could not start: check the internet connection and try again."; exit 1; }
fi
# macOS: the Mac must not fall asleep in the middle of an install or a long search
if [ "$(uname -s)" = Darwin ] && command -v caffeinate >/dev/null 2>&1; then
    exec caffeinate -i ./bin/uv run --no-project --python 3.12 start.py --app "$@"
fi
exec ./bin/uv run --no-project --python 3.12 start.py --app "$@"
