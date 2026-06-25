#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量数据库模块

用于存储和检索记忆片段的Embedding向量。
"""

import json
import os
import numpy as np
from typing import List, Dict, Any, Optional

class VectorDB:
    """
    简单的向量数据库实现
    """
    
    def __init__(self, db_path: str = "memory/vector_db.json"):
        """
        初始化向量数据库
        
        Args:
            db_path: 数据库存储路径
        """
        self.db_path = db_path
        self._ensure_dir()
        self.data = self._load_db()
    
    def _ensure_dir(self):
        """
        确保目录存在
        """
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
    
    def _load_db(self) -> Dict[str, Any]:
        """
        加载向量数据库
        
        Returns:
            数据库数据
        """
        if not os.path.exists(self.db_path):
            return {
                "vectors": {},  # {id: [vector]}
                "metadata": {},  # {id: {content, type, timestamp}}
                "next_id": 1
            }
        try:
            with open(self.db_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {
                "vectors": {},
                "metadata": {},
                "next_id": 1
            }
    
    def save(self):
        """
        保存向量数据库
        """
        with open(self.db_path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
    
    def add(self, embedding: List[float], metadata: Dict[str, Any]) -> int:
        """
        添加向量和元数据
        
        Args:
            embedding: 向量
            metadata: 元数据
            
        Returns:
            向量ID
        """
        vector_id = self.data["next_id"]
        self.data["vectors"][str(vector_id)] = embedding
        self.data["metadata"][str(vector_id)] = metadata
        self.data["next_id"] += 1
        self.save()
        return vector_id
    
    def get(self, vector_id: int) -> Optional[Dict[str, Any]]:
        """
        获取向量和元数据
        
        Args:
            vector_id: 向量ID
            
        Returns:
            包含向量和元数据的字典
        """
        vector_id_str = str(vector_id)
        if vector_id_str in self.data["vectors"]:
            return {
                "id": vector_id,
                "vector": self.data["vectors"][vector_id_str],
                "metadata": self.data["metadata"][vector_id_str]
            }
        return None
    
    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        搜索相似向量
        
        Args:
            query_embedding: 查询向量
            top_k: 返回前k个结果
            
        Returns:
            相似向量列表
        """
        results = []
        query_vec = np.array(query_embedding)
        
        for vector_id_str, vector in self.data["vectors"].items():
            vec = np.array(vector)
            # 计算余弦相似度
            similarity = np.dot(query_vec, vec) / (np.linalg.norm(query_vec) * np.linalg.norm(vec) + 1e-8)
            results.append({
                "id": int(vector_id_str),
                "similarity": float(similarity),
                "metadata": self.data["metadata"][vector_id_str]
            })
        
        # 按相似度排序
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]
    
    def delete(self, vector_id: int) -> bool:
        """
        删除向量
        
        Args:
            vector_id: 向量ID
            
        Returns:
            是否删除成功
        """
        vector_id_str = str(vector_id)
        if vector_id_str in self.data["vectors"]:
            del self.data["vectors"][vector_id_str]
            del self.data["metadata"][vector_id_str]
            self.save()
            return True
        return False
    
    def get_all(self) -> List[Dict[str, Any]]:
        """
        获取所有向量
        
        Returns:
            所有向量列表
        """
        results = []
        for vector_id_str, vector in self.data["vectors"].items():
            results.append({
                "id": int(vector_id_str),
                "vector": vector,
                "metadata": self.data["metadata"][vector_id_str]
            })
        return results

def generate_embedding(text: str) -> List[float]:
    """
    生成文本的Embedding
    
    Args:
        text: 文本
        
    Returns:
        Embedding向量
    """
    # 这里使用简单的词袋模型作为示例
    # 实际应用中应该使用更高级的Embedding模型，如OpenAI的text-embedding-ada-002
    words = text.lower().split()
    # 简单的哈希-based embedding
    embedding = [hash(word) % 1000 / 1000 for word in words[:100]]  # 限制长度为100
    # 填充到固定长度
    while len(embedding) < 100:
        embedding.append(0.0)
    return embedding


# 创建全局向量数据库实例
vector_db = VectorDB()
