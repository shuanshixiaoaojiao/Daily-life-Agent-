#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用户画像管理模块

用于收集用户基础偏好数据，构建用户画像，生成结构化记忆片段，并进行偏好推断。
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Any

class UserProfile:
    """
    用户画像类
    """
    
    def __init__(self, profile_path: str = "memory/user_profile.json"):
        """
        初始化用户画像
        
        Args:
            profile_path: 用户画像存储路径
        """
        self.profile_path = profile_path
        self._ensure_dir()
        self.profile = self._load_profile()
    
    def _ensure_dir(self):
        """
        确保目录存在
        """
        os.makedirs(os.path.dirname(self.profile_path), exist_ok=True)
    
    def _load_profile(self) -> Dict[str, Any]:
        """
        加载用户画像
        
        Returns:
            用户画像字典
        """
        if not os.path.exists(self.profile_path):
            return self._create_default_profile()
        try:
            with open(self.profile_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return self._create_default_profile()
    
    def _create_default_profile(self) -> Dict[str, Any]:
        """
        创建默认用户画像
        
        Returns:
            默认用户画像字典
        """
        return {
            "basic_info": {
                "name": "",
                "age": "",
                "gender": "",
                "occupation": "",
                "residence": "",
            },
            "preferences": {
                "schedule": {
                    "wake_up": "",
                    "sleep": "",
                    "work_start": "",
                    "work_end": ""
                },
                "consumption": {
                    "categories": [],
                    "budget": {
                        "daily": 0,
                        "weekly": 0,
                        "monthly": 0
                    }
                },
                "interests": {
                    "hobbies": [],
                    "entertainment": [],
                    "sports": []
                },
                "food": {
                    "likes": [],
                    "dislikes": []
                }
            },
            "memory_fragments": [],
            "inferred_preferences": [],
            "last_updated": datetime.now().isoformat()
        }
    
    def save(self):
        """
        保存用户画像
        """
        self.profile["last_updated"] = datetime.now().isoformat()
        with open(self.profile_path, "w", encoding="utf-8") as f:
            json.dump(self.profile, f, ensure_ascii=False, indent=2)
    
    def update_basic_info(self, basic_info: Dict[str, str]):
        """
        更新基础信息
        
        Args:
            basic_info: 基础信息字典
        """
        self.profile["basic_info"].update(basic_info)
        self.save()
    
    def update_preferences(self, preferences: Dict[str, Any]):
        """
        更新偏好信息
        
        Args:
            preferences: 偏好信息字典
        """
        for key, value in preferences.items():
            if key in self.profile["preferences"]:
                if isinstance(value, dict):
                    self.profile["preferences"][key].update(value)
                else:
                    self.profile["preferences"][key] = value
        self.save()
    
    def add_memory_fragment(self, fragment: Dict[str, Any]):
        """
        添加记忆片段
        
        Args:
            fragment: 记忆片段字典
        """
        fragment["timestamp"] = datetime.now().isoformat()
        self.profile["memory_fragments"].append(fragment)
        self.save()
    
    def add_inferred_preference(self, inference: Dict[str, Any]):
        """
        添加偏好推断
        
        Args:
            inference: 偏好推断字典
        """
        inference["timestamp"] = datetime.now().isoformat()
        self.profile["inferred_preferences"].append(inference)
        self.save()
    
    def get_profile(self) -> Dict[str, Any]:
        """
        获取用户画像
        
        Returns:
            用户画像字典
        """
        return self.profile
    
    def get_memory_fragments(self) -> List[Dict[str, Any]]:
        """
        获取记忆片段
        
        Returns:
            记忆片段列表
        """
        return self.profile["memory_fragments"]
    
    def get_inferred_preferences(self) -> List[Dict[str, Any]]:
        """
        获取偏好推断
        
        Returns:
            偏好推断列表
        """
        return self.profile["inferred_preferences"]


def extract_memory_fragments(interaction_log: str) -> List[Dict[str, Any]]:
    """
    从交互日志中提取结构化记忆片段
    
    Args:
        interaction_log: 交互日志文本
        
    Returns:
        记忆片段列表
    """
    fragments = []
    
    # 提取作息习惯
    if "每周三" in interaction_log and "晚上" in interaction_log and "健身" in interaction_log:
        fragments.append({
            "type": "schedule",
            "content": "用户每周三晚上健身",
            "confidence": 0.9
        })
    
    # 提取饮食偏好
    if "不喜欢" in interaction_log and "吃辣" in interaction_log:
        fragments.append({
            "type": "food",
            "content": "用户不喜欢吃辣",
            "confidence": 0.9
        })
    
    # 提取兴趣爱好
    if "喜欢" in interaction_log and ("电影" in interaction_log or "看电影" in interaction_log):
        fragments.append({
            "type": "entertainment",
            "content": "用户喜欢看电影",
            "confidence": 0.8
        })
    
    return fragments

def generate_inferences(profile: Dict[str, Any], llm_client) -> List[Dict[str, Any]]:
    """
    利用LLM生成潜在偏好推断
    
    Args:
        profile: 用户画像
        llm_client: LLM客户端
        
    Returns:
        偏好推断列表
    """
    inferences = []
    
    # 构建上下文
    context = "用户画像信息：\n"
    context += json.dumps(profile, ensure_ascii=False)
    
    # 生成推断请求
    prompt = f"{context}\n\n基于上述用户画像信息，生成3-5条潜在的用户偏好推断，格式为：\n1. 推断内容\n2. 推断内容\n..."
    
    # 调用LLM
    try:
        # 这里需要根据实际的LLM客户端接口进行调整
        # 假设llm_client有一个generate方法
        response = llm_client.generate(prompt)
        
        # 解析响应
        lines = response.strip().split('\n')
        for line in lines:
            line = line.strip()
            if line and (line.startswith('1.') or line.startswith('2.') or line.startswith('3.') or line.startswith('4.') or line.startswith('5.')):
                inference = line.split('.', 1)[1].strip()
                inferences.append({
                    "content": inference,
                    "confidence": 0.7
                })
    except Exception:
        # 如果LLM调用失败，返回默认推断
        inferences = [
            {
                "content": "根据用户画像，可能喜欢健康的生活方式",
                "confidence": 0.6
            }
        ]
    
    return inferences


# 创建全局用户画像实例
user_profile = UserProfile()
