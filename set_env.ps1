# AutoGLM 环境变量配置脚本 (PowerShell)
# 使用方法: 编辑此文件，填入您的配置，然后运行 .\set_env.ps1

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "AutoGLM 环境变量配置" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

# ============================================================
# 配置模型服务
# ============================================================

# 选项 1: 使用智谱 BigModel
$env:PHONE_AGENT_BASE_URL = "https://open.bigmodel.cn/api/paas/v4"
$env:PHONE_AGENT_MODEL = "autoglm-phone"
$env:PHONE_AGENT_API_KEY = "9067d6aff73742d98aeb6dda8731a56f.uCCqJpOrWGx7rwIO"

# 选项 2: 使用 ModelScope
# $env:PHONE_AGENT_BASE_URL = "https://api-inference.modelscope.cn/v1"
# $env:PHONE_AGENT_MODEL = "ZhipuAI/AutoGLM-Phone-9B"
# $env:PHONE_AGENT_API_KEY = "你的API密钥"

# 选项 3: 使用本地部署的模型
# $env:PHONE_AGENT_BASE_URL = "http://localhost:8000/v1"
# $env:PHONE_AGENT_MODEL = "autoglm-phone-9b"
# $env:PHONE_AGENT_API_KEY = "EMPTY"

Write-Host "已设置以下环境变量:" -ForegroundColor Green
Write-Host "PHONE_AGENT_BASE_URL=$env:PHONE_AGENT_BASE_URL"
Write-Host "PHONE_AGENT_MODEL=$env:PHONE_AGENT_MODEL"
Write-Host "PHONE_AGENT_API_KEY=$env:PHONE_AGENT_API_KEY"
Write-Host ""
Write-Host "注意: 这些环境变量仅在当前 PowerShell 会话有效" -ForegroundColor Yellow
Write-Host "如需永久设置，请添加到系统环境变量中" -ForegroundColor Yellow
Write-Host ""
Write-Host "现在可以使用以下命令运行 AutoGLM:" -ForegroundColor Green
Write-Host 'python main.py "你的任务"' -ForegroundColor Cyan
Write-Host ""

