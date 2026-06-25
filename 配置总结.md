# AutoGLM 配置总结

## ✅ 已完成的配置

### 1. Python 环境
- ✅ Python 3.11.7
- ✅ pip 已安装

### 2. 项目安装
- ✅ 依赖包已安装 (Pillow 12.0.0, openai 2.14.0)
- ✅ phone-agent 包已安装
- ✅ 项目可正常运行 (`python main.py --list-apps` 成功)

### 3. ADB 工具
- ✅ ADB 已安装 (版本 1.0.41)
- ✅ ADB 已添加到 PATH

## ⚠️ 待完成的配置

### 1. 设备连接
- ⚠️ 当前未检测到已连接的 Android 设备

**需要操作**:
1. 使用 USB 数据线连接手机到电脑
2. 在手机上启用 USB 调试:
   - 设置 > 关于手机 > 连续点击版本号 10 次启用开发者模式
   - 设置 > 开发者选项 > 开启 USB 调试
3. 连接时在手机上点击"允许 USB 调试"
4. 验证连接: `adb devices` 应显示设备

### 2. ADB Keyboard
- ⚠️ 需要安装 ADB Keyboard 应用

**需要操作**:
1. 下载: https://github.com/senzhk/ADBKeyBoard/blob/master/ADBKeyboard.apk
2. 安装: `adb install ADBKeyboard.apk`
3. 启用: 设置 > 系统 > 语言和输入法 > 虚拟键盘 > 启用 ADB Keyboard

### 3. 模型服务配置
- ⚠️ 需要配置模型服务

**选项 A: 使用第三方服务（推荐）**

**智谱 BigModel**:
1. 申请 API Key: https://bigmodel.cn/glm-coding
2. 编辑 `set_env.bat` 或 `set_env.ps1`，填入 API Key
3. 运行配置脚本设置环境变量

**ModelScope**:
1. 申请 API Key: https://modelscope.cn/models/ZhipuAI/AutoGLM-Phone-9B
2. 编辑 `set_env.bat` 或 `set_env.ps1`，填入 API Key
3. 运行配置脚本设置环境变量

**选项 B: 本地部署模型**
- 需要 NVIDIA GPU (建议 24GB+ 显存)
- 安装 vLLM 或 SGLang
- 下载并启动模型服务

## 📝 快速开始

### 1. 检查环境状态
```bash
python check_setup.py
```

### 2. 配置模型服务
编辑 `set_env.bat` (Windows CMD) 或 `set_env.ps1` (PowerShell)，填入您的 API Key，然后运行：
```bash
# Windows CMD
set_env.bat

# PowerShell
.\set_env.ps1
```

### 3. 连接设备
```bash
# 检查设备连接
adb devices

# 如果显示设备，可以继续
python main.py --list-devices
```

### 4. 开始使用
```bash
# 查看支持的应用
python main.py --list-apps

# 执行任务（需要先配置模型服务）
python main.py --base-url <服务地址> --model <模型名称> --apikey <API密钥> "打开微信"
```

### 5. 语音输入（可选）
安装语音依赖后，可用麦克风说任务代替打字：
```bash
# 安装语音依赖（需麦克风）
pip install SpeechRecognition PyAudio pyttsx3
# Windows 若 PyAudio 安装失败可尝试: pip install pipwin && pipwin install pyaudio

# 语音模式：不传任务时听一次语音并执行
python main.py --voice

# 交互模式下输入 v 即可用语音说任务
python main.py
# 提示 "输入任务 (v=语音):" 时输入 v，然后对着麦克风说任务
```

## 📚 参考文档

- **详细配置指南**: [CONFIG_GUIDE.md](CONFIG_GUIDE.md)
- **项目 README**: [README.md](README.md)
- **流程可视化**: [docs/流程可视化.md](docs/流程可视化.md)（Mermaid 流程图：端到端、规划、执行）
- **iOS 配置**: [docs/ios_setup/ios_setup.md](docs/ios_setup/ios_setup.md)
- **外部 API 参考**: [docs/api_references.md](docs/api_references.md)（讯飞文本改写、Kimi 等）

## 🔧 工具脚本

- `check_setup.py` - 检查环境配置状态
- `set_env.bat` - Windows CMD 环境变量配置
- `set_env.ps1` - PowerShell 环境变量配置
- `setup_config.py` - 交互式配置助手（需要交互式终端）

## 💡 提示

1. **设备连接问题**: 确保使用支持数据传输的 USB 线，不是仅充电线
2. **编码问题**: 如果遇到中文乱码，设置 `PYTHONIOENCODING=utf-8`
3. **API Key 安全**: 不要将 API Key 提交到代码仓库
4. **模型服务**: 推荐使用第三方服务，无需本地 GPU

## 🔧 无法进行虚拟键盘输入 — 排查步骤

若执行输入任务时文字没有打进输入框，按下面顺序检查：

1. **确认 ADB Keyboard 已安装且已启用**
   - 运行: `adb shell ime list -s`
   - 输出中应包含 `com.android.adbkeyboard/.AdbIME`
   - 若没有：先安装 APK，再在手机上 **设置 → 系统 → 语言和输入法 → 虚拟键盘 → 管理键盘** 里打开「ADB Keyboard」，或运行项目中的 `enable_adb_keyboard.ps1` / `enable_adb_keyboard.bat`

2. **确认输入框已聚焦**
   - 自动操作会先点击输入框再输入。若界面复杂或点击偏移，可能未真正聚焦，可尝试先手动点一下输入框再重试。

3. **部分机型需额外设置**
   - 在 **设置 → 语言和输入法** 中，将「默认键盘」临时改为 ADB Keyboard 再试；或确认当前默认键盘列表里包含 ADB Keyboard。

4. **完整环境检查**
   - 运行 `python check_setup.py`，确保「ADB Keyboard」一项显示为 OK。

## 🎯 下一步

1. 连接您的 Android 设备
2. 安装 ADB Keyboard
3. 配置模型服务（申请 API Key 或部署本地模型）
4. 运行 `python check_setup.py` 验证所有配置
5. 开始使用 AutoGLM！

