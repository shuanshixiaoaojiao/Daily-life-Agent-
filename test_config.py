#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoGLM 配置测试脚本
测试模型服务和设备连接是否正常工作
"""

import os
import sys

# 设置 Windows 控制台编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from openai import OpenAI


def test_model_service(base_url: str, model: str, api_key: str) -> bool:
    """测试模型服务连接"""
    print("=" * 60)
    print("测试模型服务连接...")
    print("=" * 60)
    print(f"Base URL: {base_url}")
    print(f"Model: {model}")
    print()
    
    try:
        client = OpenAI(
            base_url=base_url,
            api_key=api_key if api_key != "EMPTY" else None
        )
        
        # 简单的测试请求
        print("发送测试请求...")
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "你好"}],
            max_tokens=10
        )
        
        print(f"[OK] 模型服务连接成功！")
        print(f"响应: {response.choices[0].message.content[:50]}...")
        return True
    except Exception as e:
        print(f"[X] 模型服务连接失败: {str(e)}")
        return False


def main():
    """主测试流程"""
    print("=" * 60)
    print("AutoGLM 配置测试")
    print("=" * 60)
    print()
    
    # 从环境变量或命令行参数获取配置
    base_url = os.getenv("PHONE_AGENT_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    model = os.getenv("PHONE_AGENT_MODEL", "autoglm-phone")
    api_key = os.getenv("PHONE_AGENT_API_KEY", "")
    
    # 如果通过命令行参数提供
    if len(sys.argv) > 1:
        base_url = sys.argv[1] if len(sys.argv) > 1 else base_url
        model = sys.argv[2] if len(sys.argv) > 2 else model
        api_key = sys.argv[3] if len(sys.argv) > 3 else api_key
    
    if not api_key or api_key == "EMPTY":
        print("[!] 未设置 API Key")
        print("    请设置环境变量 PHONE_AGENT_API_KEY 或通过命令行参数提供")
        print()
        print("使用方法:")
        print("  python test_config.py [base_url] [model] [api_key]")
        print()
        print("或运行 set_env.bat / set_env.ps1 设置环境变量")
        return False
    
    # 测试模型服务
    success = test_model_service(base_url, model, api_key)
    
    print()
    print("=" * 60)
    if success:
        print("测试完成！配置正常，可以开始使用 AutoGLM。")
        print()
        print("示例命令:")
        print(f'  python main.py --base-url {base_url} --model "{model}" --apikey "{api_key[:20]}..." "打开设置"')
    else:
        print("测试失败！请检查配置。")
    print("=" * 60)
    
    return success


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\n测试已取消")
        sys.exit(1)

