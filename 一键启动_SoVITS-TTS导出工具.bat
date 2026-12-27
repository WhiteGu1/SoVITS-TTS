@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"

set "GSV_ROOT="
if defined GPT_SOVITS_DIR (
    if exist "%GPT_SOVITS_DIR%\GPT_SoVITS\module\models.py" set "GSV_ROOT=%GPT_SOVITS_DIR%"
)
if not defined GSV_ROOT (
    if exist "%SCRIPT_DIR%\GPT_SoVITS\module\models.py" set "GSV_ROOT=%SCRIPT_DIR%"
)
if not defined GSV_ROOT (
    for %%I in ("%SCRIPT_DIR%\..") do (
        if exist "%%~fI\GPT_SoVITS\module\models.py" set "GSV_ROOT=%%~fI"
    )
)

if not defined GSV_ROOT goto :AskRoot
goto :RootReady

:AskRoot
echo.
echo ============================================================
echo   [提示] 未在当前目录或上级目录检测到 GPT-SoVITS 主目录！
echo ============================================================
echo   本项目基于 GPT-SoVITS，不含原项目运行环境与预训练底模。
echo   推荐做法：将本文件夹复制到 GPT-SoVITS v2Pro 目录下再双击运行。
echo   临时做法：也可以直接把 GPT-SoVITS 文件夹拖入本窗口后按回车：
echo.
set /p "GSV_ROOT=请输入或拖入 GPT-SoVITS 根目录路径: "
if not defined GSV_ROOT goto :BadRoot
set "GSV_ROOT=%GSV_ROOT:"=%"
if "%GSV_ROOT:~-1%"=="\" set "GSV_ROOT=%GSV_ROOT:~0,-1%"
if not exist "%GSV_ROOT%\GPT_SoVITS\module\models.py" goto :BadRoot
goto :RootReady

:BadRoot
echo.
echo   [错误] 该路径下未找到 GPT_SoVITS\module\models.py，请检查路径！
pause
exit /b 1

:RootReady
set "PY_EXE=%GSV_ROOT%\runtime\python.exe"
if not exist "%PY_EXE%" (
    echo   [提示] 未找到 %PY_EXE%，尝试使用系统 python ...
    set "PY_EXE=python"
)

echo.
echo ============================================================
echo   SoVITS TTS 一键手机 NPU 模型导出网页正在启动...
echo   GPT-SoVITS 目录: %GSV_ROOT%
echo   Python 运行环境: %PY_EXE%
echo ============================================================
echo.

set "GPT_SOVITS_DIR=%GSV_ROOT%"
set "PATH=%GSV_ROOT%\runtime;%PATH%"
"%PY_EXE%" -I "%SCRIPT_DIR%\sovits_tts_tools\webui_mobile.py" --gpt-sovits-dir "%GSV_ROOT%" %*
if errorlevel 1 (
    echo.
    echo   [错误] 启动失败，请查看上方报错信息。
)
pause
exit /b 0
