@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if exist ".venv\Scripts\activate.bat" (
    call ".venv\Scripts\activate.bat"
) else if exist "%USERPROFILE%\Projects\ml-sstv\.venv\Scripts\activate.bat" (
    call "%USERPROFILE%\Projects\ml-sstv\.venv\Scripts\activate.bat"
)

echo [1/4] Checking PyInstaller...
python -c "import PyInstaller" 2>nul || pip install --quiet pyinstaller

echo [2/4] Building standalone executable: dist\ml-radio-shack.exe ...
pyinstaller ^
    --noconfirm ^
    --clean ^
    --onefile ^
    --name ml-radio-shack ^
    --paths "%CD%" ^
    --add-data "USER_MANUAL.md;." ^
    --collect-submodules shack ^
    --collect-submodules modes ^
    --collect-submodules common ^
    --collect-all sounddevice ^
    --collect-binaries onnxruntime ^
    --collect-data onnxruntime ^
    --hidden-import PIL._tkinter_finder ^
    --hidden-import onnxruntime.quantization ^
    --hidden-import xmlrpc.client ^
    --hidden-import live_prefilter_gui ^
    --hidden-import cli_prefilter ^
    --hidden-import shack_console_gui ^
    --hidden-import auto_mode_detector ^
    --exclude-module torch ^
    --exclude-module torchvision ^
    --exclude-module torchaudio ^
    --exclude-module matplotlib ^
    --exclude-module pytest ^
    app_launcher.py

echo [3/4] Creating external writable folders in dist\ ...
for %%D in (exports\light exports\heavy exports\custom sstv_images sstv_templates captures recordings training_captures transcripts\clips) do (
    if not exist "dist\%%D" mkdir "dist\%%D"
)
copy /y USER_MANUAL.md dist\ >nul 2>nul
copy /y LICENSE dist\ >nul 2>nul
copy /y THIRD_PARTY_NOTICES.md dist\ >nul 2>nul
if exist sstv_images xcopy /e /i /y sstv_images dist\sstv_images\ >nul 2>nul
if exist sstv_templates xcopy /e /i /y sstv_templates dist\sstv_templates\ >nul 2>nul
for %%T in (light heavy custom) do (
    if exist "exports\%%T\*.onnx" copy /y "exports\%%T\*.onnx" "dist\exports\%%T\" >nul 2>nul
    if exist "exports\%%T\*.onnx.data" copy /y "exports\%%T\*.onnx.data" "dist\exports\%%T\" >nul 2>nul
)

echo [4/4] Done! Run: dist\ml-radio-shack.exe
