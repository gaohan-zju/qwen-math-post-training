# Qwen2.5-1.5B LoRA DPO 训练实验

用同一条用户请求下的人类偏好对训练一份 LoRA 适配器。Qwen2.5-1.5B-Instruct 同时是训练起点和冻结参考模型。每对样本包含 `prompt`、`chosen` 和 `rejected`。脚本在同一份权重上启用 LoRA 计算当前模型的分数，关闭 LoRA 计算参考分数。

## 数据

使用 NVIDIA HelpSteer2 的 `preference` 标注，固定版本 `990b2711a36180dd19d9c94b8627844866f8982a`，CC BY 4.0。从官方 `train` 选取 256 对英语样本，保留人类偏好强度绝对值至少为 2 的条目，按强度符号确定 `chosen` 和 `rejected`。对主题、长度和重复 prompt 做过滤，最长 512 token。每条记录保留源文件行号，`data/manifest.json` 保留上游和导出文件的 SHA256。数据修改包括筛选、改写字段结构和去除文本两端空白。 [NVIDIA 数据卡](https://huggingface.co/datasets/nvidia/HelpSteer2/blob/990b2711a36180dd19d9c94b8627844866f8982a/README.md) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

在联网机器上可重新生成训练数据。以下命令在 `dpo` 目录运行。`MODEL` 沿用主 README 中设定的绝对路径。

```bash
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
huggingface-cli download nvidia/HelpSteer2 --repo-type dataset \
  --revision 990b2711a36180dd19d9c94b8627844866f8982a \
  --local-dir helpsteer2 preference/preference.jsonl.gz
python prepare_preferences.py helpsteer2/preference/preference.jsonl.gz --model-dir "$MODEL"
python prepare_preference_holdout.py helpsteer2/preference/preference.jsonl.gz \
  --model-dir "$MODEL" --output validation_pairs
```

## 损失怎么计算

先对 `chosen` 和 `rejected` 各算一次整段回答的 log probability。每段分数是回答 token（含 EOS）对应 log probability 的和。提示词仍作为上下文，计算分数时屏蔽 prompt 和 padding。

```text
当前差值 = 当前模型 logP(chosen | prompt) − 当前模型 logP(rejected | prompt)
参考差值 = 参考模型 logP(chosen | prompt) − 参考模型 logP(rejected | prompt)
margin = 当前差值 − 参考差值
DPO loss = -logsigmoid(beta * margin)
```

`margin = 0` 时，loss 为 `ln(2) ≈ 0.6931`。标准 LoRA 零增量初始化让第一对样本的当前分数与参考分数相等，首次反向传播便可以开始调整 LoRA。随后同一对样本的 `margin` 衡量当前模型相对参考模型增加了多少对 `chosen` 的偏好。 [DPO 原论文](https://arxiv.org/abs/2305.18290)

## 离线训练

在本仓库的项目目录进入 `dpo` 后执行。沿用主 README 的依赖及 `MODEL` 设置，要求 BF16 CUDA 环境。默认 `beta=0.1`、学习率 `5e-5`、rank 8、目标层 `q_proj` 和 `v_proj`。

```bash
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1
python train_dpo.py inspect --model-dir "$MODEL"
python -u train_dpo.py train --model-dir "$MODEL" \
  --steps 8 --pairs-per-step 1 --run-dir runs/dpo-smoke
python -u train_dpo.py train --model-dir "$MODEL" \
  --steps 128 --pairs-per-step 2 --run-dir runs/dpo-128
```

8 步用于检查链路，128 步从同一冻结底座重新初始化 LoRA，每步累计两对样本的梯度，共读 256 对。`steps.jsonl` 保留逐步 loss、margin 和梯度范数，`training.json` 保留第一对训练样本在训练前后的四个分数、检查点权重哈希、更新的 adapter 张量数、耗时和显存峰值。`step-8`、`step-64` 和 `step-128` 是可加载的 LoRA 权重快照。跨步骤的 batch 样本会变，读日志时先用 `training_pair_probe` 理解同一对样本的变化。

## RTX 4090 实测

128 个优化步共使用 256 对偏好样本，PyTorch 2.5.1+cu124，BF16。训练计时为 110.87 秒，PyTorch 峰值已分配显存为 8,460.54 MiB，约 8.26 GiB。LoRA 可训练参数为 1,089,536，占总参数的 0.0705%。训练前后有 112 个 LoRA 张量发生变化，报告中记录了第 8、64 和 128 步权重的 SHA256。第 128 步适配器哈希为 `967537257d19e5523e3f91833bc9074901f27b5b40cc3dd4cf785f3db63e641d`。

| 源文件第 500 行 | chosen logP | rejected logP | 分差 | 相对参考的 margin | DPO loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始化，等于冻结参考 | −94.8874 | −123.1755 | 28.2881 | 0.0000 | 0.6931 |
| 第 128 步优化后 | −97.3887 | −127.9250 | 30.5363 | 2.2482 | 0.5870 |

这对训练样本里，两份回答的绝对 logP 都下降，`rejected` 降得更多，于是 `chosen − rejected` 的分差增大。用 `beta=0.1` 得到 `-logsigmoid(0.1 × 2.2482) ≈ 0.5870`。这是对同一训练样本更新方向的检查。

第 128 步的 `dpo_loss=1.0590` 是另一批两对样本在当步反向传播前的平均损失。每步 loss 是对各对样本分别做 `-logsigmoid` 后取均值，日志里的 `margin` 是两对 margin 的均值。`grad_norm` 记录裁剪前的值，优化器使用裁剪后的梯度。整程平均损失 `0.7026` 汇总各步遇到的训练对及当时参数，固定样本前后的变化请看上表。

## 官方验证集偏好排序

从同一版本 HelpSteer2 的官方 `val` 中保留 63 对样本。沿用训练的偏好强度与长度条件，并按归一化后的 prompt 排除所有官方训练集重复项。全量报告包含更广的主题，同时单独统计命中训练主题筛选条件的 12 对样本。对每对回答比较冻结基座与固定的第 128 步适配器，记录把 `chosen` 排在前面的次数、相对参考 margin 和 DPO loss。

```bash
python -u evaluate_preference_holdout.py --model-dir "$MODEL" \
  --dpo-run runs/dpo-128 --output runs/dpo-128/validation.json
```

| 验证范围 | 基座偏好排序命中 | DPO 偏好排序命中 | DPO 目标平均 loss（基座 → 适配器） |
| --- | ---: | ---: | ---: |
| 全部 63 对 | 26/63 | 26/63 | 0.6931 → 0.7030 |
| 命中训练主题的 12 对 | 5/12 | 5/12 | 0.6931 → 0.7270 |

在全部 63 对中，适配器对 `chosen` 相对 `rejected` 的分差有 34 对比基座更大，偏好排序是否命中的结果逐对保持一致。这次单种子训练的验证集偏好命中率持平，平均 DPO loss 上升。详见[验证集结果摘要](results/helpsteer2-validation-summary.json)。
