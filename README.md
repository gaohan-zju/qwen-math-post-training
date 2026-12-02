# Qwen2.5-1.5B 数学后训练实验

在单张 RTX 4090 上，用 GSM8K 实现数学 **SFT → GRPO**。项目比较两档 SFT 预算、两个 GRPO 随机种子与固定权重的留出集表现，并测量单卡训练各阶段耗时。另有一组基于 HelpSteer2 的 DPO 训练和偏好排序验证。

## 主要结果

六组权重在此前项目评测未用过的 **935 道 GSM8K 官方测试题**上采用同一提示、贪心解码、256 token 生成上限和数值判分。括号内是相对同一 SFT 起点的净变化。

| SFT 预算 | 纯 SFT | SFT → GRPO，种子 42 | SFT → GRPO，种子 43 |
| --- | ---: | ---: | ---: |
| 512 题，256 次更新 | 561/935 | 557/935（−4） | 559/935（−2） |
| 2,048 题，1,024 次更新 | 565/935 | 569/935（+4） | 561/935（−4） |

在另一批固定 128 题上，四组接续 GRPO 均有提升，净增 1–10 题。935 题复核中只有一组净增，四组变化幅度均在 0.43 个百分点以内。这两档 SFT 预算同时改变了数据量和优化步数。 [128 题报告](results/gsm8k-scaling-seed43-128.json) · [935 题报告](results/gsm8k-remaining-935-summary.json)

- **GRPO 训练预算复核。** 固定 2,048 题 SFT 起点，复现种子 42 和 43 的第 64 步权重，分别继续到 256 步。在同一批 935 道留出题上，正确数分别为 **569 → 569**、**561 → 564**。增加 192 次更新后，两个种子分别净增 0 题和 3 题，未观察到一致的额外收益。 [实验记录](EXPERIMENTS.md#grpo-训练预算复核) · [结果报告](results/grpo-budget-256-summary.json)
- **训练耗时。** 从同一 512 题 SFT 权重出发，在 RTX 4090 上复跑 32 次 GRPO 更新。同步 CUDA 的分段计时中，rollout 占 142.09 秒的 **87.0%**，生成吞吐为 81.67 token/s。第 8 步和第 32 步适配器哈希与原运行一致。计时包括生成前后的模板、分词和解码。 [计时报告](results/grpo-phase-profile-32.json)
- **DPO。** 在 256 对 HelpSteer2 训练偏好上做 128 次更新。官方验证集筛出的 63 对中，基座和适配器对人工偏好的排序命中均为 **26/63**。平均 DPO loss 为 0.6931 → 0.7030。 [DPO 实验说明](dpo/README.md) · [验证结果](dpo/results/helpsteer2-validation-summary.json)

## 训练与评测

数学 SFT 只监督回答及结束 token。接续阶段将 SFT LoRA 合并进 BF16 基座，作为 GRPO 的初始策略和冻结参考，再训练一份新的 LoRA。每道题从当时的策略采样 4 份回答，用最终数值正确性给 0/1 奖励。组内标准化奖励提供相对优势，训练用采样时旧策略 log probability 计算概率比，用固定参考策略计算样本 KL。每个有对有错的组做两次更新。训练预算复核使用两个种子，各自保存 64、128 和 256 步检查点。 [GRPO 原论文](https://arxiv.org/abs/2402.03300)

训练题、采样观察题和评测题做了去重与切分校验。935 道题另外排除三批已经用于项目评测的 128 道题。逐题报告保存修复和回退，评测前核对适配器 SHA-256。 [实验记录与奖励规则](EXPERIMENTS.md) · [935 题切分清单](remaining_holdout/manifest.json)

## 复现

从项目目录运行。CPU 可先核对数据和判分器。实测训练环境是 Linux、Python 3.10、PyTorch 2.5.1+cu124、BF16 RTX 4090。

```bash
python -m unittest discover -s tests -v

python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

export MODEL="$PWD/models/qwen2.5-1.5b-instruct"
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir "$MODEL"
export HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
```

项目包含实验用数据切分、脚本和结果报告。`MODEL` 也可以指向已下载的同版本权重。模型及训练生成的适配器由跑实验的环境保存。 [固定模型版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

### 最小 GPU 试跑

```bash
python -u train_grpo.py train --model-dir "$MODEL" --answer-format explicit \
  --max-prompts 64 --steps 8 --run-dir runs/grpo-smoke-8
```

### 数学 SFT → GRPO、种子与预算对照

```bash
python -u train_math_sft.py --model-dir "$MODEL" --run-dir runs/math-sft-256
python -u train_grpo.py train --model-dir "$MODEL" --sft-run runs/math-sft-256 \
  --max-prompts 256 --steps 64 --seed 42 --answer-format explicit --run-dir runs/math-sft-grpo-64
python -u run_scaling.py --model-dir "$MODEL"
python -u run_sft2048_seed43.py --model-dir "$MODEL"
python -u verify_remaining_holdout.py --model-dir "$MODEL"
```

`run_scaling.py` 和后续脚本可复用完整的训练及评测。大留出集评测逐组保存预测，完成后在 `runs/gsm8k-remaining-holdout/summary.json` 查看六组结果。

### 延长 GRPO 至 256 步

如果 `runs/math-sft-1024` 还没有生成，先用 `math_sft_2048` 做 1,024 次 SFT 更新。接着用同一份权重运行双种子 GRPO 及两轮评测。

```bash
python -u train_math_sft.py --model-dir "$MODEL" --data-dir math_sft_2048 \
  --steps 1024 --run-dir runs/math-sft-1024
python -u run_grpo_budget.py --model-dir "$MODEL" --sft-run runs/math-sft-1024
```

结果写入 `runs/grpo-update-budget-v1/summary.json`。脚本可复用同一协议下已完成的运行和逐模型预测，并报告历史第 64 步权重哈希是否一致。

### DPO 训练与验证

```bash
python -u dpo/train_dpo.py train --model-dir "$MODEL" \
  --steps 128 --pairs-per-step 2 --run-dir dpo/runs/dpo-128
python -u dpo/evaluate_preference_holdout.py --model-dir "$MODEL" \
  --dpo-run dpo/runs/dpo-128 --output dpo/runs/dpo-128/validation.json
```

### 训练分段计时

```bash
python -u train_grpo.py train --model-dir "$MODEL" --sft-run runs/math-sft-256 \
  --answer-format explicit --max-prompts 256 --steps 32 --seed 42 --profile \
  --run-dir runs/math-sft-grpo-profile-32
python summarize_grpo_profile.py --original runs/math-sft-grpo-64/report.json \
  --profiled runs/math-sft-grpo-profile-32/report.json
```

## 代码入口

| 文件 | 职责 |
| --- | --- |
| [train_math_sft.py](train_math_sft.py) 与 [tokenize_sft.py](tokenize_sft.py) | 答案 token 掩码、SFT 更新、保存适配器 |
| [train_grpo.py](train_grpo.py) | rollout、组内优势、策略裁剪、KL、阶段计时 |
| [math_data.py](math_data.py) 与 [audit_rewards.py](audit_rewards.py) | 数值判分、固定回答的奖励规则复核 |
| [verify_scaling.py](verify_scaling.py) 与 [verify_remaining_holdout.py](verify_remaining_holdout.py) | 固定权重校验、逐题对照、留出集评测 |
| [run_grpo_budget.py](run_grpo_budget.py) | 双种子连续训练、64/128/256 步检查点对照、奖励与 KL 分段统计 |
| [dpo/train_dpo.py](dpo/train_dpo.py) | 回答 log probability、DPO margin 和成对训练损失 |

## 数据与模型来源

- GSM8K 使用 OpenAI 官方固定版本。导出文件保留源行号，整理了输出结构、数值答案与参考解法中的计算器标记。 [上游数据](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) · [MIT 许可](data/LICENSE-GSM8K)
- HelpSteer2 来自 NVIDIA。导出文件保留源行号，按偏好强度和长度等条件筛选，并将标签映射为 `chosen` / `rejected`。 [上游数据卡](https://huggingface.co/datasets/nvidia/HelpSteer2/blob/990b2711a36180dd19d9c94b8627844866f8982a/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Qwen2.5-1.5B-Instruct 使用固定模型版本。 [模型卡与许可](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)
