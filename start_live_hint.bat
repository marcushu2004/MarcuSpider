@echo off
setlocal EnableExtensions EnableDelayedExpansion
rem ============================================================
rem 蜘蛛纸牌实时建议悬浮窗启动器（只读，绝不点击牌桌）
rem
rem 用法：
rem   start_live_hint.bat                 自动找纸牌窗口
rem   start_live_hint.bat --pid 1234      指定窗口进程
rem   start_live_hint.bat --interval 0.5  改轮询间隔
rem
rem 只做环境自检不启动窗口：
rem   set LIVE_HINT_CHECK_ONLY=1  然后运行本 bat
rem ============================================================

cd /d "%~dp0"

set "PYEXE="
set "PYWEXE="
set "ERRLOG=%TEMP%\marcospider_live_hint.err"

echo [1/4] 查找可用的 Python 解释器 ...

rem --- 候选一：py 启动器（官方安装默认带，最可靠） ---
py -3 -c "import sys" >nul 2>nul
if not errorlevel 1 (
    for /f "delims=" %%i in ('py -3 -c "import sys;print(sys.executable)" 2^>nul') do set "PYEXE=%%i"
)

rem --- 候选二：常见的按用户安装目录，取版本号最高的 ---
if not defined PYEXE (
    for /f "delims=" %%d in ('dir /b /ad /o-n "%LOCALAPPDATA%\Programs\Python\Python3*" 2^>nul') do (
        if not defined PYEXE if exist "%LOCALAPPDATA%\Programs\Python\%%d\python.exe" set "PYEXE=%LOCALAPPDATA%\Programs\Python\%%d\python.exe"
    )
)

rem --- 候选三：PATH 中的 python，排除 WindowsApps 下的 0 字节存根 ---
if not defined PYEXE (
    for /f "delims=" %%i in ('where python 2^>nul') do (
        if not defined PYEXE (
            echo.%%i | find /i "WindowsApps" >nul || set "PYEXE=%%i"
        )
    )
)

if not defined PYEXE (
    echo.
    echo [x] 没找到可用的 Python。
    echo     请先安装 Python 3.11+（安装时勾选 "Add python.exe to PATH" 和 "py launcher"），
    echo     或关闭 Windows 设置 - 应用执行别名里的 python.exe / python3.exe。
    echo.
    pause
    exit /b 1
)

rem 排除 0 字节占位文件（WindowsApps 存根的典型特征）
for %%F in ("%PYEXE%") do (
    if %%~zF LSS 10000 (
        echo [x] 该路径不可用（疑似占位文件）: %PYEXE%
        echo     请在 Windows 设置里关闭 python.exe 的应用执行别名后重试。
        pause
        exit /b 1
    )
)

echo     使用解释器: %PYEXE%

rem --- 对应的 pythonw.exe（同目录），用于无控制台启动 ---
set "PYWEXE=%PYEXE:python.exe=pythonw.exe%"
if not exist "%PYWEXE%" set "PYWEXE="

echo [2/4] 检查依赖 ...
"%PYEXE%" -c "import uiautomation, comtypes, pygetwindow" >nul 2>nul
if errorlevel 1 (
    echo.
    echo [x] 缺少依赖：uiautomation / comtypes / pygetwindow
    echo     请执行下面的命令安装后重试：
    echo.
    echo     "%PYEXE%" -m pip install uiautomation comtypes pygetwindow
    echo.
    pause
    exit /b 1
)

echo [3/4] 检查工程模块 ...
"%PYEXE%" -c "import sys; sys.path.insert(0, r'%CD%'); import marcospider.uia_board, marcospider.solver, marcospider.cli" >nul 2>"%ERRLOG%"
if errorlevel 1 (
    echo.
    echo [x] 工程模块导入失败，错误信息：
    echo -------------------------------------------
    type "%ERRLOG%"
    echo -------------------------------------------
    pause
    exit /b 1
)

if defined LIVE_HINT_CHECK_ONLY (
    echo [4/4] 自检通过，按 LIVE_HINT_CHECK_ONLY 要求不启动窗口。
    endlocal
    exit /b 0
)

echo [4/4] 启动实时建议悬浮窗 ...
echo     若纸牌窗口没开，悬浮窗会提示"没找到纸牌窗口"，把纸牌开到前台即可。
type nul > "%ERRLOG%"

if defined PYWEXE (
    start "" "%PYWEXE%" "%CD%\tools\live_hint.py" %* 2>"%ERRLOG%"
) else (
    start "" "%PYEXE%" "%CD%\tools\live_hint.py" %*
)

rem 等两秒看是否秒退，秒退就把原因打出来，不让窗口默默消失
rem 用 ping 代替 timeout：timeout 在无交互控制台时会阻塞
ping -n 3 127.0.0.1 >nul 2>nul
for %%F in ("%ERRLOG%") do (
    if %%~zF GTR 0 (
        echo.
        echo [x] 悬浮窗启动失败，错误信息：
        echo -------------------------------------------
        type "%ERRLOG%"
        echo -------------------------------------------
        pause
        endlocal
        exit /b 1
    )
)

endlocal
exit /b 0
