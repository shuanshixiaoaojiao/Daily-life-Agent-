## 本地 Planner（提示词优化 + 偏好落地）训练/推理

目标：训练一个本地 7B 小模型（`Qwen2.5-7B-Instruct`）用于“提示词优化 + 偏好落地 + 任务拆解”，输出**严格 JSON**，再把 `phone_task` 交给 `autoglm-phone` 执行。

你的机器（RTX 3060 6GB）建议使用 **QLoRA 4-bit** + 省显存配置。

### 1) 安装依赖（在你的 conda 环境中）

```powershell
python -m pip install -U pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install transformers peft accelerate bitsandbytes datasets trl sentencepiece
```

验证 GPU：

```powershell
python -c "import torch; print(torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

### 2) 标注数据格式

数据放在 `local_planner/data/train.jsonl`（一行一个样本），格式见 `local_planner/data/SCHEMA.md`。

先用校验脚本检查：

```powershell
python local_planner/validate_dataset.py local_planner/data/train.jsonl
```

### 3) 训练（QLoRA）

```powershell
python local_planner/train_qlora.py ^
  --base_model Qwen/Qwen2.5-7B-Instruct ^
  --train_file local_planner/data/train.jsonl ^
  --output_dir local_planner/output/qwen2.5-7b-planner-lora ^
  --max_seq_len 768
```

如果显存不足（OOM），按顺序降低：
- `--max_seq_len 512`
- `--lora_r 4`
- `--grad_accum 16`

### 4) 本地推理（测试训练效果）

```powershell
python local_planner/infer_local_planner.py ^
  --base_model Qwen/Qwen2.5-7B-Instruct ^
  --lora_dir local_planner/output/qwen2.5-7b-planner-lora ^
  --user_text "我喜欢吃水果，给我点一个冰淇淋" ^
  --profile_file memory/user_profile.json
```

### 5) 接入项目（替换 Kimi 规划）

训练完成后，我们可以新增一个 `local_model_planner.py`（或改 `multi_model_planner.py`）：
- 优先调用本地 planner 得到 JSON
- 失败时再回退到 Kimi（可选）

