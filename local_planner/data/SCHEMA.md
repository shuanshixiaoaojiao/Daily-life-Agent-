## 训练数据 Schema（JSONL）

文件：`local_planner/data/train.jsonl`

每一行是一个 JSON 对象，包含 2 个字段：

- `input`
  - `user_text`：用户原始输入（自然语言）
  - `profile`：用户画像（建议直接放 `user_profile.json` 的子集，至少包含 `preferences.food.likes/dislikes`）
  - `recent_history`：可选，最近若干条历史（列表，元素可含 `task` / `result_summary`）
- `output`：**严格 JSON 字符串**，必须可被 `json.loads` 解析，字段必须齐全：
  - `preference_alignment`：中文，说明如何把用户表述与画像对齐（偏好落地/提示词优化）
  - `steps`：字符串数组，3~6 步
  - `phone_task`：中文指令文本（交给 `autoglm-phone` 执行，必须具体）

### 示例

```json
{
  "input": {
    "user_text": "我喜欢吃水果，给我点一个冰淇淋",
    "profile": {
      "preferences": {
        "food": {
          "likes": ["西瓜"],
          "dislikes": []
        }
      }
    },
    "recent_history": []
  },
  "output": "{\"preference_alignment\":\"用户说喜欢水果且要点冰淇淋，画像明确喜欢西瓜，因此将需求具体化为西瓜味冰淇淋。\",\"steps\":[\"将需求具体化为：点一份西瓜味冰淇淋/雪糕。\",\"打开外卖或常用点餐应用，搜索‘西瓜味 冰淇淋’。\",\"选择评分高且符合口味的商品，下单前提示用户确认支付。\"],\"phone_task\":\"请在手机上打开外卖或常用点餐应用，搜索并为用户下单一份西瓜味冰淇淋（或西瓜口味雪糕）；若有多款，优先选评分高的商品；支付前务必提示用户确认。\"}"
}
```

