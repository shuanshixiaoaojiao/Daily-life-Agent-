@echo off
REM AutoGLM 环境变量配置脚本 (Windows)
REM 使用方法: 编辑此文件，填入您的配置，然后运行 set_env.bat

echo ============================================================
echo AutoGLM 环境变量配置
echo ============================================================
echo.

REM ============================================================
REM 配置模型服务
REM ============================================================

REM 选项 1: 使用智谱 BigModel
set PHONE_AGENT_BASE_URL=https://open.bigmodel.cn/api/paas/v4
set PHONE_AGENT_MODEL=autoglm-phone
set PHONE_AGENT_API_KEY=9067d6aff73742d98aeb6dda8731a56f.uCCqJpOrWGx7rwIO

REM 选项 2: 使用 ModelScope
REM set PHONE_AGENT_BASE_URL=https://api-inference.modelscope.cn/v1
REM set PHONE_AGENT_MODEL=ZhipuAI/AutoGLM-Phone-9B
REM set PHONE_AGENT_API_KEY=你的API密钥

REM 选项 3: 使用本地部署的模型
REM set PHONE_AGENT_BASE_URL=http://localhost:8000/v1
REM set PHONE_AGENT_MODEL=autoglm-phone-9b
REM set PHONE_AGENT_API_KEY=EMPTY

echo 已设置以下环境变量:
echo PHONE_AGENT_BASE_URL=%PHONE_AGENT_BASE_URL%
echo PHONE_AGENT_MODEL=%PHONE_AGENT_MODEL%
echo PHONE_AGENT_API_KEY=%PHONE_AGENT_API_KEY%
echo.
echo 注意: 这些环境变量仅在当前命令行窗口有效
echo 如需永久设置，请添加到系统环境变量中
echo.
echo 现在可以使用以下命令运行 AutoGLM:
echo python main.py "你的任务"
echo.

