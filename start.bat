@echo off
chcp 65001 >nul
title 求职助手 Agent - 服务运行中（关闭此窗口即停止）
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [错误] 没有找到 .venv 虚拟环境，请先在项目目录执行：
    echo     python -m venv .venv
    echo     .venv\Scripts\activate
    echo     pip install -r requirements.txt
    pause
    exit /b 1
)

if not exist ".env" (
    echo [错误] 没有找到 .env 配置文件，请先复制 .env.example 为 .env 并填入 LLM_API_KEY
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

echo 正在启动求职助手 Agent 服务……
echo 启动后请在浏览器打开：http://localhost:8000/
echo 使用期间请不要关闭本窗口；按 Ctrl+C 或关闭窗口即可停止服务。
echo.
uvicorn app.main:app --port 8000

pause
