# AutoGLM 快速开始指南

## ✅ 当前配置状态

根据检查，您的环境已完全配置好：

- ✅ **ADB 工具**: 已安装 (版本 1.0.41)
- ✅ **设备连接**: 已连接 (FQR4JFKJCITS8LPZ)
- ✅ **ADB Keyboard**: 已安装并启用
- ✅ **Python 依赖**: 已安装 (openai 2.14.0, Pillow 12.0.0)
- ✅ **模型服务**: 已配置并测试成功 (智谱 BigModel)

## 🚀 开始使用

### 方法 1: 使用环境变量（推荐）

在 PowerShell 中运行：
```powershell
# 设置环境变量
$env:PYTHONIOENCODING='utf-8'
$env:PHONE_AGENT_BASE_URL='https://open.bigmodel.cn/api/paas/v4'
$env:PHONE_AGENT_MODEL=''
$env:PHONE_AGENT_API_KEY=''

# 运行任务
python main.py "打开设置"
```

或运行配置脚本：
```powershell
.\set_env.ps1
$env:PYTHONIOENCODING='utf-8'
python main.py "打开设置"
```

### 方法 2: 使用命令行参数

```powershell
$env:PYTHONIOENCODING='utf-8'
python main.py --base-url https://open.bigmodel.cn/api/paas/v4 --model "autoglm-phone" --apikey "9067d6aff73742d98aeb6dda8731a56f.uCCqJpOrWGx7rwIO" "打开设置"
```

## 📝 常用命令

### 查看支持的应用
```powershell
$env:PYTHONIOENCODING='utf-8'
python main.py --list-apps
```

### 查看已连接设备
```powershell
$env:PYTHONIOENCODING='utf-8'
python main.py --list-devices
```

### 执行任务示例

```powershell
# 打开应用
python main.py --base-url https://open.bigmodel.cn/api/paas/v4 --model "autoglm-phone" --apikey "你的API密钥" "打开微信"

# 搜索内容
python main.py --base-url https://open.bigmodel.cn/api/paas/v4 --model "autoglm-phone" --apikey "你的API密钥" "打开小红书搜索美食攻略"

# 发送消息
python main.py --base-url https://open.bigmodel.cn/api/paas/v4 --model "autoglm-phone" --apikey "你的API密钥" "打开微信，给文件传输助手发送消息：测试"
```

### 交互模式

不提供任务参数时，会进入交互模式：
```powershell
$env:PYTHONIOENCODING='utf-8'
python main.py --base-url https://open.bigmodel.cn/api/paas/v4 --model "autoglm-phone" --apikey "你的API密钥"
```

## 🔧 测试配置

运行测试脚本验证配置：
```powershell
$env:PYTHONIOENCODING='utf-8'
python test_config.py
```

或使用环境检查脚本：
```powershell
python check_setup.py
```

## ⚠️ 注意事项

1. **ADB Keyboard 启用**: 
   - 如果遇到 "ADB Keyboard is not installed" 错误，但实际已安装
   - 运行 `enable_adb_keyboard.bat` 或 `enable_adb_keyboard.ps1` 启用
   - 或手动运行: `adb shell ime enable com.android.adbkeyboard/.AdbIME`

2. **编码问题**: 在 PowerShell 中运行前，建议先设置 `$env:PYTHONIOENCODING='utf-8'` 以避免中文乱码

3. **API Key 安全**: 
   - 不要将 API Key 提交到代码仓库
   - 建议使用环境变量而不是命令行参数

4. **设备连接**:
   - 确保手机保持连接
   - 如果连接断开，运行 `adb devices` 检查

5. **模型服务**:
   - 当前使用智谱 BigModel 服务
   - 模型名称: `autoglm-phone` (小写)
   - 如果遇到连接问题，检查网络和 API Key

## 📚 更多信息

- **详细配置指南**: [CONFIG_GUIDE.md](CONFIG_GUIDE.md)
- **项目文档**: [README.md](README.md)
- **配置总结**: [配置总结.md](配置总结.md)
- **更多详细文档可参考**:[docs]

## 🎯 下一步

1. 尝试执行一些简单任务，如"打开设置"
2. 测试不同的应用，如微信、小红书等
3. 探索更多功能，参考 README.md 中的示例

祝使用愉快！🎉
