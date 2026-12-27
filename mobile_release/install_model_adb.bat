@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

set "REL_DIR=%~dp0"
if "%REL_DIR:~-1%"=="\" set "REL_DIR=%REL_DIR:~0,-1%"
set "ADB=%REL_DIR%\adb\adb.exe"
set "PACKAGE=com.example.simpletts"
set "SRC_DIR=%~1"
set "MODEL_NAME=%~2"

if "%SRC_DIR%"=="" (
    echo 用法：将导出的 onnx_npu 文件夹拖拽到此 bat 图标上，或运行：
    echo   install_model_adb.bat ^<onnx_npu目录^> [角色名称]
    pause
    exit /b 1
)

if exist "%SRC_DIR%\onnx_npu\hifigan_dec.onnx" set "SRC_DIR=%SRC_DIR%\onnx_npu"
if not exist "%SRC_DIR%\hifigan_dec.onnx" (
    echo [错误] 目录内未找到 hifigan_dec.onnx: %SRC_DIR%
    pause
    exit /b 1
)

if "%MODEL_NAME%"=="" (
    if exist "%SRC_DIR%\metadata.json" (
        for /f "tokens=2 delims=:," %%a in ('findstr /C:"model_name" "%SRC_DIR%\metadata.json"') do (
            set "MODEL_NAME=%%~a"
            set "MODEL_NAME=!MODEL_NAME: =!"
            set "MODEL_NAME=!MODEL_NAME:"=!"
        )
    )
    if "!MODEL_NAME!"=="" (
        for %%I in ("%SRC_DIR%\..") do set "MODEL_NAME=%%~nxI"
    )
)

for /f "tokens=1" %%d in ('"%ADB%" devices 2^>nul ^| findstr /R /C:"device$"') do set "DEVICE=%%d"
if not defined DEVICE (
    echo [错误] 未检测到已授权的 Android 设备！
    pause
    exit /b 1
)

set "STG=/sdcard/Download/_sovitstts_stage_%MODEL_NAME%"
set "DST=/sdcard/Android/data/%PACKAGE%/files/models/%MODEL_NAME%/onnx_npu"
echo 正在推送模型 [%MODEL_NAME%] 到 %DEVICE% ...
"%ADB%" -s %DEVICE% shell "mkdir -p \"%STG%\" \"%DST%\""
for %%F in (t2s_int8.onnx vits_enc_flow.onnx hifigan_dec.onnx prompts_and_tables.bin metadata.json symbols_v2.json) do (
    echo   -^> %%F
    "%ADB%" -s %DEVICE% push "%SRC_DIR%\%%F" "%STG%/%%F"
    "%ADB%" -s %DEVICE% shell "mv -f \"%STG%/%%F\" \"%DST%/%%F\""
)
"%ADB%" -s %DEVICE% shell "rm -rf \"%STG%\" \"/sdcard/Android/data/%PACKAGE%/cache/qnn_ctx_v1/%MODEL_NAME%_*\" && chmod -R 777 \"%DST%\""
echo [OK] 模型 [%MODEL_NAME%] 推送完成！
"%ADB%" -s %DEVICE% shell am start -n %PACKAGE%/.MainActivity >nul 2>&1
pause
exit /b 0
