#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
备忘录数据库模块

用于存储和管理用户的备忘录信息，包括时间、内容等。
"""

import sqlite3
import os
from datetime import datetime
from typing import List, Dict, Optional

class MemoDatabase:
    """
    备忘录数据库类
    """
    
    def __init__(self, db_path: str = "memory/memos.db"):
        """
        初始化数据库
        
        Args:
            db_path: 数据库文件路径
        """
        # 确保目录存在
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        
        self.db_path = db_path
        self._create_table()
    
    def _create_table(self):
        """
        创建备忘录表
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS memos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
            ''')
            conn.commit()
    
    def add_memo(self, content: str) -> int:
        """
        添加一条备忘录
        
        Args:
            content: 备忘录内容
            
        Returns:
            备忘录ID
        """
        now = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO memos (content, created_at, updated_at) VALUES (?, ?, ?)",
                (content, now, now)
            )
            conn.commit()
            return cursor.lastrowid
    
    def get_all_memos(self) -> List[Dict]:
        """
        获取所有备忘录
        
        Returns:
            备忘录列表
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM memos ORDER BY created_at DESC")
            return [dict(row) for row in cursor.fetchall()]
    
    def get_memo_by_id(self, memo_id: int) -> Optional[Dict]:
        """
        根据ID获取备忘录
        
        Args:
            memo_id: 备忘录ID
            
        Returns:
            备忘录字典，如果不存在返回None
        """
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM memos WHERE id = ?", (memo_id,))
            row = cursor.fetchone()
            return dict(row) if row else None
    
    def update_memo(self, memo_id: int, content: str) -> bool:
        """
        更新备忘录
        
        Args:
            memo_id: 备忘录ID
            content: 新内容
            
        Returns:
            是否更新成功
        """
        now = datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE memos SET content = ?, updated_at = ? WHERE id = ?",
                (content, now, memo_id)
            )
            conn.commit()
            return cursor.rowcount > 0
    
    def delete_memo(self, memo_id: int) -> bool:
        """
        删除备忘录
        
        Args:
            memo_id: 备忘录ID
            
        Returns:
            是否删除成功
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memos WHERE id = ?", (memo_id,))
            conn.commit()
            return cursor.rowcount > 0
    
    def clear_all_memos(self) -> bool:
        """
        清空所有备忘录
        
        Returns:
            是否清空成功
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memos")
            conn.commit()
            return True


# 创建全局数据库实例
memo_db = MemoDatabase()
