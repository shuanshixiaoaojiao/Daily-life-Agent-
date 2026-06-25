#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoGLM 使用示例
使用 PhoneAgent API 执行任务
"""

import os
import sys

# 设置 Windows 控制台编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

from phone_agent import PhoneAgent
from phone_agent.model import ModelConfig

# 配置模型服务
# 选项 1: 使用智谱 BigModel (推荐)
# 从环境变量读取配置，如果没有则使用默认值
model_config = ModelConfig(
    base_url=os.getenv("PHONE_AGENT_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
    model_name=os.getenv("PHONE_AGENT_MODEL", "autoglm-phone"),
    api_key=os.getenv("PHONE_AGENT_API_KEY", "9067d6aff73742d98aeb6dda8731a56f.uCCqJpOrWGx7rwIO"),
)

# 选项 2: 使用本地部署的模型 (需要先启动模型服务)
# model_config = ModelConfig(
#     base_url="http://localhost:8000/v1",
#     model_name="autoglm-phone-9b",
#     api_key="EMPTY",
# )

# 选项 3: 从环境变量读取配置
# model_config = ModelConfig(
#     base_url=os.getenv("PHONE_AGENT_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"),
#     model_name=os.getenv("PHONE_AGENT_MODEL", "autoglm-phone"),
#     api_key=os.getenv("PHONE_AGENT_API_KEY", "EMPTY"),
# )

try:
    # 创建 Agent
    print("正在创建 PhoneAgent...")
    agent = PhoneAgent(model_config=model_config)
    
    # 执行任务
    print("\n执行任务: 打开淘宝搜索监控")
    print("=" * 60)
    result = agent.run("打开淘宝搜索监控，价格在200元以内，筛选出性价比最高，功能最齐全的10个监控，并给出监控的详细内容")

    
    print("\n" + "=" * 60)
    print("任务完成！")
    print("=" * 60)
    print(f"结果: {result}")
    
except Exception as e:
    print(f"\n错误: {e}")
    print("\n可能的原因:")
    print("1. 模型服务未运行或不可访问")
    print("2. API Key 不正确")
    print("3. 网络连接问题")
    print("4. 设备未连接")
    print("\n解决方案:")
    print("1. 检查模型服务配置是否正确")
    print("2. 运行 'python check_setup.py' 检查环境")
    print("3. 运行 'python test_config.py' 测试模型服务连接")
    sys.exit(1)

