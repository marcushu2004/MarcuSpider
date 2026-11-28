@echo off
rem 启动蜘蛛纸牌实时建议悬浮窗（只读模式，不会动你的牌）
rem 用法：start_live_hint.bat            自动找纸牌窗口
rem       start_live_hint.bat --pid 1234  指定窗口进程
cd /d "%~dp0"
set PY=
for %%p in (pythonw.exe) do if not defined PY set PY=%%~$PATH:p
if not defined PY set PY=pythonw.exe
if not exist "%PY%" set PY=python.exe
start "" "%PY%" "tools\live_hint.py" %*
