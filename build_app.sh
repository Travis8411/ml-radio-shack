#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

COPY_MODELS=1
INSTALL_DESKTOP=0
for arg in "$@"; do
    case "$arg" in
        --no-copy-models) COPY_MODELS=0 ;;
        --install-desktop) INSTALL_DESKTOP=1 ;;
        -h|--help)
            echo "Usage: ./build_app.sh [--no-copy-models] [--install-desktop]"
            echo "  --no-copy-models   Rebuild dist/ml-radio-shack without re-copying exports/"
            echo "  --install-desktop  Create ~/.local/share/applications/ml-radio-shack.desktop"
            exit 0
            ;;
    esac
done

if [[ -f "$SCRIPT_DIR/.venv/bin/activate" ]]; then
    source "$SCRIPT_DIR/.venv/bin/activate"
elif [[ -f "$HOME/Projects/ml-sstv/.venv/bin/activate" ]]; then
    source "$HOME/Projects/ml-sstv/.venv/bin/activate"
fi

echo "[1/4] Checking PyInstaller..."
python3 -c "import PyInstaller" 2>/dev/null || pip install --quiet pyinstaller

echo "[2/4] Building standalone executable: dist/ml-radio-shack ..."
pyinstaller \
    --noconfirm \
    --clean \
    --onefile \
    --name ml-radio-shack \
    --paths "$SCRIPT_DIR" \
    --add-data "USER_MANUAL.md:." \
    --collect-submodules shack \
    --collect-submodules modes \
    --collect-submodules common \
    --collect-all sounddevice \
    --collect-binaries onnxruntime \
    --collect-data onnxruntime \
    --hidden-import PIL._tkinter_finder \
    --hidden-import onnxruntime.quantization \
    --hidden-import xmlrpc.client \
    --hidden-import live_prefilter_gui \
    --hidden-import cli_prefilter \
    --hidden-import shack_console_gui \
    --hidden-import auto_mode_detector \
    --exclude-module torch \
    --exclude-module torchvision \
    --exclude-module torchaudio \
    --exclude-module matplotlib \
    --exclude-module pytest \
    app_launcher.py

echo "[3/4] Setting up external writable folders in dist/ ..."
mkdir -p dist/exports/light dist/exports/heavy dist/exports/custom \
         dist/sstv_images dist/sstv_templates dist/captures dist/recordings dist/training_captures

cp -f USER_MANUAL.md LICENSE THIRD_PARTY_NOTICES.md dist/ 2>/dev/null || true

if [[ -d sstv_images ]]; then
    cp -rn sstv_images/. dist/sstv_images/ 2>/dev/null || true
fi
if [[ -d sstv_templates ]]; then
    cp -rn sstv_templates/. dist/sstv_templates/ 2>/dev/null || true
fi

if [[ "$COPY_MODELS" -eq 1 && -d exports ]]; then
    echo "    Syncing ONNX models into dist/exports/ (updatable anytime without rebuilding)..."
    for tier in light heavy custom; do
        if [[ -d "exports/$tier" ]]; then
            cp -f "exports/$tier"/*.onnx "dist/exports/$tier/" 2>/dev/null || true
            cp -f "exports/$tier"/*.onnx.data "dist/exports/$tier/" 2>/dev/null || true
        fi
    done
fi

if [[ "$INSTALL_DESKTOP" -eq 1 ]]; then
    DESKTOP_FILE="$HOME/.local/share/applications/ml-radio-shack.desktop"
    mkdir -p "$(dirname "$DESKTOP_FILE")"
    cat << DESK > "$DESKTOP_FILE"
[Desktop Entry]
Name=ML Radio Shack Console
Comment=Amateur Radio Neural Prefilter, Multi-Decoder, CAT/Rotor, APRS Map & SSTV Studio
Exec=$SCRIPT_DIR/dist/ml-radio-shack --repo-dir $SCRIPT_DIR
Path=$SCRIPT_DIR/dist
Terminal=false
Type=Application
Categories=AudioVideo;HamRadio;Utility;
DESK
    echo "    Installed desktop launcher -> $DESKTOP_FILE"
fi

echo "[4/4] Build complete!"
ls -lh dist/ml-radio-shack
echo ""
echo "Run standalone GUI:     ./dist/ml-radio-shack"
echo "Run compact PipeWire:   ./dist/ml-radio-shack --compact"
echo "Run headless CLI:       ./dist/ml-radio-shack --cli --tier heavy --auto --decode --multi"
echo "Use live repo folder:   ./dist/ml-radio-shack --data-dir \"$SCRIPT_DIR\""
