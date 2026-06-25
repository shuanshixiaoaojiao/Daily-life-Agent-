# 外部 API 参考文档

本文件记录项目中可能用到的外部服务 API 文档链接，便于查阅与集成。

---

## 讯飞开放平台

### 文本改写 API（Text Rewriting）
- **文档地址**：https://www.xfyun.cn/doc/nlp/textRewriting/API.html
- **鉴权说明**：https://www.xfyun.cn/doc/nlp/textRewriting/API.html#%E9%89%B4%E6%9D%83%E8%AF%B4%E6%98%8E
- **功能**：基于讯飞文本改写引擎，通过改变语句顺序或近义词替换等方式改写中文句子或段落。
- **本项目用途**：对用户原始输入做**提示词优化**（语序调整、近义替换、合规改写、错别字修正等），提升送入 Kimi 前的输入质量。
- **适用场景**：若需对用户输入做“同义改写/合规改写”等预处理，可考虑集成此 API。
- **传输方式**：HTTP(S) POST
- **鉴权**：APIKey + APISecret，使用 HMAC-SHA256 签名（详见文档）。

> 注：文本改写 API 与讯飞星火大模型（Spark LLM）为不同产品；若需调用星火大模型做对话/规划，请参阅讯飞星火开放平台文档。

---

## Kimi 与讯飞的混合使用

项目支持 **Kimi** 与 **讯飞文本改写** 协同工作，形成「讯飞提示词优化 + Kimi 规划」的流水线。

### 角色分工

| 环节         | 服务                 | 用途                                             |
| ------------ | -------------------- | ------------------------------------------------ |
| 提示词优化   | 讯飞文本改写 API     | 对用户原始输入做规范化、同义改写、合规改写，优化送入下游的提示词 |
| 规划         | Kimi（Moonshot）     | 情感分析、偏好落地、任务拆解、生成 `phone_task`   |

### 推荐流程

```mermaid
flowchart LR
    A[用户输入] --> B{讯飞启用?}
    B -->|是| C[讯飞提示词优化]
    B -->|否| D[Kimi 规划]
    C --> D
    D --> E[phone_task]
    E --> F[autoglm-phone 执行]
```

```
用户输入 → [可选] 讯飞提示词优化（文本改写） → Kimi 规划 → phone_task → autoglm-phone 执行
```

- **启用讯飞提示词优化**：在 `.env` 中配置 `XFYUN_APP_ID`、`XFYUN_API_KEY`、`XFYUN_API_SECRET`，并设置 `XFYUN_TEXT_REWRITE_ENABLED=1`。
- **未配置或关闭**：直接使用原始用户输入进入 Kimi 规划。

### 适用场景

- **启用讯飞提示词优化**：用户输入口语化、错别字多、需合规改写（如敏感词替换）时，先由讯飞优化提示词再送入 Kimi。
- **只用 Kimi**：输入较规范、更看重偏好落地的场景。

### 实现位置

- 讯飞客户端：`xfyun_text_rewrite.py`（可选依赖）
- 规划入口：`multi_model_planner.py` 中的 `plan_with_kimi_safe` 在进入 Kimi 前可选调用讯飞改写。

---

## Moonshot（Kimi）

### Kimi K2 / K2.5 大模型
- **开放平台**：https://platform.moonshot.cn/
- **Playground**：https://platform.moonshot.cn/playground
- **本项目用途**：多模型规划（情感分析、偏好落地、任务拆解、生成 phone_task），参见 `multi_model_planner.py`。

---

## 其他

如需添加更多 API 参考，可在此文档中追加。
