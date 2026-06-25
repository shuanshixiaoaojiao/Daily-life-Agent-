#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoGLM 环境检查脚本
非交互式检查当前配置状态
"""

import subprocess
import sys
from typing import Tuple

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


def main():
    """主检查流程"""
    print("=" * 60)
    print("AutoGLM 环境检查")
    print("=" * 60)
    print()
    
    all_ok = True
    
    # 1. 检查 ADB
    print("[1] 检查 ADB 工具...")
    success, output = run_command("adb version")
    if success:
        version_line = output.split('\n')[0] if output else '已安装'
        print(f"    [OK] ADB 已安装: {version_line}")
    else:
        print("    [X] ADB 未安装或未添加到 PATH")
        print("        下载地址: https://developer.android.com/tools/releases/platform-tools")
        all_ok = False
    print()
    
    # 2. 检查设备连接
    print("[2] 检查设备连接...")
    success, output = run_command("adb devices")
    if success:
        lines = output.strip().split('\n')[1:] if output else []
        devices = [line.split()[0] for line in lines if line.strip() and 'device' in line]
        if devices:
            print(f"    [OK] 检测到 {len(devices)} 个设备:")
            for device in devices:
                print(f"         - {device}")
        else:
            print("    [!] 未检测到已连接的设备")
            print("        请确保:")
            print("        1. 手机已通过 USB 连接到电脑")
            print("        2. 手机已启用 USB 调试 (设置 > 开发者选项 > USB 调试)")
            print("        3. 手机上已授权 USB 调试 (连接时会弹出授权框)")
            all_ok = False
    else:
        print("    [X] 无法执行 adb devices 命令")
        all_ok = False
    print()
    
    # 3. 检查 ADB Keyboard
    devices = []
    if success:
        lines = output.strip().split('\n')[1:] if output else []
        devices = [line.split()[0] for line in lines if line.strip() and 'device' in line]
    
    if devices:
        print("[3] 检查 ADB Keyboard...")
        success, output = run_command('adb shell pm list packages | findstr adbkeyboard')
        if success and 'adbkeyboard' in output.lower():
            print("    [OK] ADB Keyboard 已安装")
        else:
            print("    [!] ADB Keyboard 未安装")
            print("        下载地址: https://github.com/senzhk/ADBKeyBoard/blob/master/ADBKeyboard.apk")
            print("        安装后需要在: 设置 > 系统 > 语言和输入法 > 虚拟键盘 中启用")
            all_ok = False
        print()
    
    # 4. 检查 Python 依赖
    print("[4] 检查 Python 依赖...")
    try:
        import phone_agent
        print("    [OK] phone-agent 包已安装")
    except ImportError:
        print("    [X] phone-agent 包未安装")
        print("        运行: pip install -e .")
        all_ok = False
    
    try:
        from openai import OpenAI
        import openai
        if hasattr(openai, '__version__'):
            version = openai.__version__
            major = int(version.split('.')[0])
            if major >= 2:
                print(f"    [OK] openai 版本: {version} (>= 2.9.0)")
            else:
                print(f"    [!] openai 版本: {version} (需要 >= 2.9.0)")
                print("        运行: pip install --upgrade openai>=2.9.0")
                all_ok = False
    except ImportError:
        print("    [X] openai 包未安装")
        all_ok = False
    
    try:
        from PIL import Image
        import PIL
        version = PIL.__version__
        major = int(version.split('.')[0])
        if major >= 12:
            print(f"    [OK] Pillow 版本: {version} (>= 12.0.0)")
        else:
            print(f"    [!] Pillow 版本: {version} (需要 >= 12.0.0)")
            print("        运行: pip install --upgrade Pillow>=12.0.0")
            all_ok = False
    except ImportError:
        print("    [X] Pillow 包未安装")
        all_ok = False
    print()
    
    # 5. 检查模型服务配置
    print("[5] 检查模型服务配置...")
    import os
    base_url = os.getenv("PHONE_AGENT_BASE_URL", "")
    model = os.getenv("PHONE_AGENT_MODEL", "")
    api_key = os.getenv("PHONE_AGENT_API_KEY", "")
    
    if base_url:
        print(f"    [OK] BASE_URL: {base_url}")
    else:
        print("    [!] 未设置 PHONE_AGENT_BASE_URL")
        print("        默认值: http://localhost:8000/v1")
    
    if model:
        print(f"    [OK] MODEL: {model}")
    else:
        print("    [!] 未设置 PHONE_AGENT_MODEL")
        print("        默认值: autoglm-phone-9b")
    
    if api_key and api_key != "EMPTY":
        print("    [OK] API_KEY: 已设置")
    else:
        print("    [!] 未设置 PHONE_AGENT_API_KEY")
        print("        如果使用第三方服务，需要设置 API Key")
    print()
    
    # 总结
    print("=" * 60)
    if all_ok:
        print("检查完成！所有基本配置正常。")
        print()
        print("下一步:")
        print("1. 如果还未配置模型服务，请参考 CONFIG_GUIDE.md")
        print("2. 运行测试: python main.py --list-apps")
    else:
        print("检查完成！发现一些问题需要解决。")
        print()
        print("请根据上述提示修复问题后，再次运行此脚本检查。")
    print("=" * 60)


if __name__ == "__main__":
    main()

