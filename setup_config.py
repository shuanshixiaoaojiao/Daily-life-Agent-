#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoGLM 配置助手
帮助用户配置模型服务和设备连接
"""

import os
import subprocess
import sys
from typing import Optional, Tuple

# 设置 Windows 控制台编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')


def run_command(cmd: str) -> Tuple[bool, str]:
    """运行命令并返回结果"""
    try:
        result = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, encoding='utf-8', errors='ignore'
        )
        return result.returncode == 0, result.stdout.strip()
    except Exception as e:
        return False, str(e)


def check_adb() -> bool:
    """检查 ADB 是否安装"""
    success, output = run_command("adb version")
    if success:
        version_line = output.split('\n')[0] if output else '已安装'
        print(f"[OK] ADB 已安装: {version_line}")
        return True
    else:
        print("[X] ADB 未安装或未添加到 PATH")
        print("   请从以下地址下载并配置:")
        print("   https://developer.android.com/tools/releases/platform-tools")
        return False


def check_devices() -> Tuple[bool, list]:
    """检查已连接的设备"""
    success, output = run_command("adb devices")
    if not success:
        return False, []
    
    lines = output.strip().split('\n')[1:]  # 跳过第一行 "List of devices attached"
    devices = []
    for line in lines:
        if line.strip() and 'device' in line:
            device_id = line.split()[0]
            devices.append(device_id)
    
    if devices:
        print(f"[OK] 检测到 {len(devices)} 个设备:")
        for device in devices:
            print(f"   - {device}")
        return True, devices
    else:
        print("[!] 未检测到已连接的设备")
        print("   请确保:")
        print("   1. 手机已通过 USB 连接到电脑")
        print("   2. 手机已启用 USB 调试")
        print("   3. 手机上已授权 USB 调试")
        return False, []


def check_adb_keyboard(device_id: Optional[str] = None) -> bool:
    """检查 ADB Keyboard 是否安装"""
    device_flag = f"-s {device_id}" if device_id else ""
    success, output = run_command(f'adb {device_flag} shell pm list packages | findstr adbkeyboard')
    
    if success and 'adbkeyboard' in output.lower():
        print("[OK] ADB Keyboard 已安装")
        return True
    else:
        print("[!] ADB Keyboard 未安装")
        print("   下载地址: https://github.com/senzhk/ADBKeyBoard/blob/master/ADBKeyboard.apk")
        print("   安装后需要在系统设置中启用")
        return False


def test_model_service(base_url: str, model: str, api_key: str = "EMPTY") -> bool:
    """测试模型服务是否可用"""
    try:
        from openai import OpenAI
        
        client = OpenAI(
            base_url=base_url,
            api_key=api_key if api_key != "EMPTY" else None
        )
        
        # 简单的测试请求
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "test"}],
            max_tokens=10
        )
        print(f"[OK] 模型服务连接成功")
        return True
    except Exception as e:
        print(f"[X] 模型服务连接失败: {str(e)}")
        return False


def main():
    """主配置流程"""
    print("=" * 60)
    print("AutoGLM 配置助手")
    print("=" * 60)
    print()
    
    # 1. 检查 ADB
    print("【步骤 1】检查 ADB 工具...")
    if not check_adb():
        print("\n请先安装并配置 ADB 工具后再继续。")
        return
    print()
    
    # 2. 检查设备连接
    print("【步骤 2】检查设备连接...")
    has_devices, devices = check_devices()
    print()
    
    # 3. 检查 ADB Keyboard
    if has_devices:
        print("【步骤 3】检查 ADB Keyboard...")
        check_adb_keyboard(devices[0] if devices else None)
        print()
    
    # 4. 配置模型服务
    print("【步骤 4】配置模型服务...")
    print()
    print("请选择模型服务类型:")
    print("1. 使用第三方服务 (推荐，无需本地 GPU)")
    print("2. 本地部署模型 (需要 GPU 和高配置)")
    print("3. 跳过，稍后手动配置")
    
    choice = input("\n请输入选项 (1/2/3): ").strip()
    
    if choice == "1":
        print("\n可用的第三方服务:")
        print("1. 智谱 BigModel")
        print("   - base-url: https://open.bigmodel.cn/api/paas/v4")
        print("   - model: autoglm-phone")
        print("   - 申请地址: https://bigmodel.cn/glm-coding")
        print()
        print("2. ModelScope (魔搭社区)")
        print("   - base-url: https://api-inference.modelscope.cn/v1")
        print("   - model: ZhipuAI/AutoGLM-Phone-9B")
        print("   - 申请地址: https://modelscope.cn/models/ZhipuAI/AutoGLM-Phone-9B")
        print()
        
        service_choice = input("请选择服务 (1/2): ").strip()
        
        if service_choice == "1":
            base_url = "https://open.bigmodel.cn/api/paas/v4"
            model = "autoglm-phone"
        elif service_choice == "2":
            base_url = "https://api-inference.modelscope.cn/v1"
            model = "ZhipuAI/AutoGLM-Phone-9B"
        else:
            print("无效选项，跳过配置")
            return
        
        api_key = input("请输入您的 API Key: ").strip()
        
        if api_key:
            print("\n正在测试模型服务连接...")
            if test_model_service(base_url, model, api_key):
                # 保存配置到环境变量文件
                config_file = ".env"
                with open(config_file, "w", encoding="utf-8") as f:
                    f.write(f"PHONE_AGENT_BASE_URL={base_url}\n")
                    f.write(f"PHONE_AGENT_MODEL={model}\n")
                    f.write(f"PHONE_AGENT_API_KEY={api_key}\n")
                print(f"\n[OK] 配置已保存到 {config_file}")
                print("\n使用方式:")
                print(f'python main.py --base-url {base_url} --model "{model}" --apikey "{api_key}" "你的任务"')
            else:
                print("\n[!] 模型服务测试失败，请检查 API Key 是否正确")
        else:
            print("[!] 未输入 API Key，跳过配置")
    
    elif choice == "2":
        print("\n本地部署模型需要:")
        print("1. NVIDIA GPU (建议 24GB+ 显存)")
        print("2. 安装 vLLM 或 SGLang")
        print("3. 下载约 20GB 的模型文件")
        print()
        print("详细步骤请参考 README.md 中的 '选项 B: 自行部署模型' 部分")
        print()
        base_url = input("请输入本地模型服务地址 (默认: http://localhost:8000/v1): ").strip()
        if not base_url:
            base_url = "http://localhost:8000/v1"
        model = input("请输入模型名称 (默认: autoglm-phone-9b): ").strip()
        if not model:
            model = "autoglm-phone-9b"
        
        print("\n正在测试模型服务连接...")
        if test_model_service(base_url, model):
            config_file = ".env"
            with open(config_file, "w", encoding="utf-8") as f:
                f.write(f"PHONE_AGENT_BASE_URL={base_url}\n")
                f.write(f"PHONE_AGENT_MODEL={model}\n")
            print(f"\n[OK] 配置已保存到 {config_file}")
        else:
            print("\n[!] 模型服务连接失败，请确保服务正在运行")
    
    else:
        print("已跳过模型服务配置")
    
    print()
    print("=" * 60)
    print("配置完成！")
    print("=" * 60)
    print()
    print("下一步:")
    if not has_devices:
        print("1. 连接您的 Android 设备并启用 USB 调试")
        print("2. 运行 'adb devices' 确认设备已连接")
    print("3. 使用以下命令开始使用 AutoGLM:")
    print("   python main.py --list-apps  # 查看支持的应用")
    print("   python main.py \"你的任务\"  # 执行任务")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n配置已取消")
        sys.exit(0)

