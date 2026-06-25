# AutoGLM 配置指南

本文档将帮助您完成 AutoGLM 的配置，包括模型服务和设备连接。

## 快速检查

运行以下命令检查当前环境状态：

```bash
python check_setup.py
```

## 一、设备连接配置

### Android 设备

#### 1. 安装 ADB 工具

- **Windows**: 从 [Android 开发者官网](https://developer.android.com/tools/releases/platform-tools?hl=zh-cn) 下载 platform-tools
- 解压后，将目录添加到系统 PATH 环境变量
- 验证安装: `adb version`

#### 2. 配置手机

1. **启用开发者模式**
   - 进入 `设置 > 关于手机`
   - 连续快速点击 `版本号` 约 10 次
   - 直到出现"开发者模式已启用"提示

2. **启用 USB 调试**
   - 进入 `设置 > 开发者选项`
   - 开启 `USB 调试`
   - 部分机型需要同时开启 `USB 调试(安全设置)`

3. **连接设备**
   - 使用 USB 数据线连接手机和电脑
   - 确保数据线支持数据传输（不是仅充电线）
   - 手机上会弹出授权框，点击"允许"
   - 验证连接: `adb devices` 应显示设备列表

#### 3. 安装 ADB Keyboard

ADB Keyboard 用于在手机上输入文本，**必须安装**。

1. 下载: [ADBKeyboard.apk](https://github.com/senzhk/ADBKeyBoard/blob/master/ADBKeyboard.apk)
2. 安装到手机: `adb install ADBKeyboard.apk`
3. 启用输入法:
   - 进入 `设置 > 系统 > 语言和输入法 > 虚拟键盘`
   - 启用 `ADB Keyboard`
   - 或使用命令: `adb shell ime enable com.android.adbkeyboard/.AdbIME`

### iOS 设备

请参考专门的 iOS 配置文档: [docs/ios_setup/ios_setup.md](docs/ios_setup/ios_setup.md)

## 二、模型服务配置

AutoGLM 需要模型服务来处理视觉理解和任务规划。您有两种选择：

### 选项 A: 使用第三方服务（推荐）

无需本地 GPU，直接使用已部署的模型服务。

#### 1. 智谱 BigModel

- **文档**: https://docs.bigmodel.cn/cn/api/introduction
- **申请地址**: https://bigmodel.cn/glm-coding
- **配置参数**:
  - `--base-url`: `https://open.bigmodel.cn/api/paas/v4`
  - `--model`: `autoglm-phone`
  - `--apikey`: 在智谱平台申请的 API Key

**使用示例**:
```bash
python main.py --base-url https://open.bigmodel.cn/api/paas/v4 --model "autoglm-phone" --apikey "your-api-key" "打开微信"
```

#### 2. ModelScope (魔搭社区)

- **文档**: https://modelscope.cn/models/ZhipuAI/AutoGLM-Phone-9B
- **申请地址**: https://modelscope.cn/models/ZhipuAI/AutoGLM-Phone-9B
- **配置参数**:
  - `--base-url`: `https://api-inference.modelscope.cn/v1`
  - `--model`: `ZhipuAI/AutoGLM-Phone-9B`
  - `--apikey`: 在 ModelScope 平台申请的 API Key

**使用示例**:
```bash
python main.py --base-url https://api-inference.modelscope.cn/v1 --model "ZhipuAI/AutoGLM-Phone-9B" --apikey "your-api-key" "打开微信"
```

#### 3. 使用环境变量（可选）

您可以将配置保存到环境变量，避免每次输入：

**Windows (CMD)**:
```cmd
set PHONE_AGENT_BASE_URL=https://open.bigmodel.cn/api/paas/v4
set PHONE_AGENT_MODEL=autoglm-phone
set PHONE_AGENT_API_KEY=your-api-key
```

**Windows (PowerShell)**:
```powershell
$env:PHONE_AGENT_BASE_URL="https://open.bigmodel.cn/api/paas/v4"
$env:PHONE_AGENT_MODEL="autoglm-phone"
$env:PHONE_AGENT_API_KEY="your-api-key"
```

**Linux/Mac**:
```bash
export PHONE_AGENT_BASE_URL=https://open.bigmodel.cn/api/paas/v4
export PHONE_AGENT_MODEL=autoglm-phone
export PHONE_AGENT_API_KEY=your-api-key
```

### 选项 B: 本地部署模型

需要 NVIDIA GPU（建议 24GB+ 显存）和较高配置。

#### 1. 安装推理引擎

选择 vLLM 或 SGLang 之一：

**使用 vLLM**:
```bash
pip install vllm
```

**使用 SGLang**:
```bash
pip install sglang
```

#### 2. 启动模型服务

**使用 vLLM**:
```bash
python3 -m vllm.entrypoints.openai.api_server \
  --served-model-name autoglm-phone-9b \
  --allowed-local-media-path / \
  --mm-encoder-tp-mode data \
  --mm_processor_cache_type shm \
  --mm_processor_kwargs "{\"max_pixels\":5000000}" \
  --max-model-len 25480 \
  --chat-template-content-format string \
  --limit-mm-per-prompt "{\"image\":10}" \
  --model zai-org/AutoGLM-Phone-9B \
  --port 8000
```

**使用 SGLang**:
```bash
python3 -m sglang.launch_server --model-path zai-org/AutoGLM-Phone-9B \
  --served-model-name autoglm-phone-9b \
  --context-length 25480 \
  --mm-enable-dp-encoder \
  --mm-process-config '{"image":{"max_pixels":5000000}}' \
  --port 8000
```

模型服务启动后，可通过 `http://localhost:8000/v1` 访问。

#### 3. 验证模型服务

运行检查脚本验证部署：

```bash
python scripts/check_deployment_cn.py --base-url http://localhost:8000/v1 --model autoglm-phone-9b
```

## 三、验证配置

### 1. 检查环境

```bash
python check_setup.py
```

### 2. 查看支持的应用

```bash
python main.py --list-apps
```

### 3. 测试连接

```bash
# 列出已连接设备
python main.py --list-devices

# 测试简单任务（需要先配置模型服务）
python main.py --base-url <模型服务地址> --model <模型名称> "打开设置"
```

## 四、常见问题

### 设备未找到

1. 检查 USB 调试是否已开启
2. 检查数据线是否支持数据传输
3. 检查手机上是否已授权 USB 调试
4. 尝试重启 ADB: `adb kill-server && adb start-server`

### 文本输入不工作

1. 确保已安装 ADB Keyboard
2. 在系统设置中启用 ADB Keyboard
3. Agent 会在需要时自动切换到 ADB Keyboard

### 模型服务连接失败

1. 检查 API Key 是否正确
2. 检查网络连接
3. 如果使用本地服务，确保服务正在运行
4. 检查防火墙是否阻止连接

### Windows 编码问题

如果遇到编码错误，在运行命令前设置环境变量：

```cmd
set PYTHONIOENCODING=utf-8
python main.py ...
```

## 五、快速开始

配置完成后，您可以开始使用 AutoGLM：

```bash
# 交互模式
python main.py --base-url <模型服务地址> --model <模型名称> --apikey <API密钥>

# 执行单个任务
python main.py --base-url <模型服务地址> --model <模型名称> --apikey <API密钥> "打开微信，给文件传输助手发消息：测试"
```

更多使用示例请参考 [README.md](README.md)。

