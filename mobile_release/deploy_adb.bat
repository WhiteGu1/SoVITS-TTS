@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

set "REL_DIR=%~dp0"
if "%REL_DIR:~-1%"=="\" set "REL_DIR=%REL_DIR:~0,-1%"
set "ADB=%REL_DIR%\adb\adb.exe"
set "APK=%REL_DIR%\SoVITS-TTS.apk"
set "PACKAGE=com.example.simpletts"
set "REMOTE_BASE=/sdcard/Android/data/%PACKAGE%/files/models"

set "MODELS_ROOT=%ANDROID_MODELS_DIR%"
if not defined MODELS_ROOT (
    for %%D in ("%REL_DIR%\..\android_models" "%REL_DIR%\..\..\android_models") do (
        if exist "%%~fD" set "MODELS_ROOT=%%~fD"
    )
)

echo.
echo ============================================================
echo   SoVITS TTS -- ADB 一键安装 APK 与推送模型
echo ============================================================
echo.

"%ADB%" devices 2>nul | findstr /R /C:"device$" >nul 2>&1
if errorlevel 1 (
    echo   [错误] 未检测到已授权的 Android 设备！
    echo   提示：不想折腾 USB 调试可直接用网页下载 SoVITS-TTS.apk 和 *_npu.zip，
    echo         在手机 App 内点击「导入模型包 (.zip)」即可！
    pause
    exit /b 1
)

for /f "tokens=1" %%d in ('"%ADB%" devices 2^>nul ^| findstr /R /C:"device$"') do set "DEVICE=%%d"
echo   [OK] 已连接设备: %DEVICE%

if exist "%APK%" (
    echo.
    echo [1/3] 正在安装 SoVITS-TTS.apk ...
    "%ADB%" -s %DEVICE% install -r "%APK%"
    if errorlevel 1 (
        echo   [提示] 直接安装被拦截，已推送到 /sdcard/Download/SoVITS-TTS.apk 请手动安装...
        "%ADB%" -s %DEVICE% push "%APK%" /sdcard/Download/SoVITS-TTS.apk
    ) else (
        echo   [OK] SoVITS-TTS.apk 安装成功
    )
)

if "%~1"=="--apk-only" (
    pause
    exit /b 0
)

if not defined MODELS_ROOT (
    echo.
    echo   [提示] 未自动找到 android_models 目录，请先运行网页导出工具。
    pause
    exit /b 0
)

echo.
echo [2/3] 扫描并推送 NPU 模型 (%MODELS_ROOT%)...
set "TARGET=%~1"
set "COUNT=0"
for /d %%M in ("%MODELS_ROOT%\*") do (
    set "MNAME=%%~nxM"
    set "SKIP=0"
    if defined TARGET (
        if /i not "!MNAME!"=="!TARGET!" set "SKIP=1"
    )
    if "!SKIP!"=="0" if exist "%%M\onnx_npu\hifigan_dec.onnx" (
        set /a COUNT+=1
        echo.
        echo   -- 推送模型: !MNAME!
        set "STG=/sdcard/Download/_sovitstts_stage_!MNAME!"
        set "DST=%REMOTE_BASE%/!MNAME!/onnx_npu"
        "%ADB%" -s %DEVICE% shell "mkdir -p \"!STG!\" \"!DST!\""
        for %%F in (t2s_int8.onnx vits_enc_flow.onnx hifigan_dec.onnx prompts_and_tables.bin metadata.json symbols_v2.json) do (
            if exist "%%M\onnx_npu\%%F" (
                echo      -^> %%F
                "%ADB%" -s %DEVICE% push "%%M\onnx_npu\%%F" "!STG!/%%F"
                "%ADB%" -s %DEVICE% shell "mv -f \"!STG!/%%F\" \"!DST!/%%F\""
            )
        )
        "%ADB%" -s %DEVICE% shell "rm -rf \"!STG!\" \"/sdcard/Android/data/%PACKAGE%/cache/qnn_ctx_v1/!MNAME!_*\" && chmod -R 777 \"!DST!\""
        echo   [OK] !MNAME! 推送完成（已清理旧 NPU 编译缓存）
    )
)

echo.
echo [3/3] 完成！共推送 %COUNT% 个 NPU 模型。
"%ADB%" -s %DEVICE% shell am start -n %PACKAGE%/.MainActivity >nul 2>&1
pause
exit /b 0
