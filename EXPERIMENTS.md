# 数学 SFT 与 GRPO 实验记录

运行环境和主结果见 [README](README.md)。以下命令沿用 README 中设置的模型目录变量。

## 数据和奖励

训练数据是 OpenAI GSM8K 官方训练集。按种子 42 从固定版本抽取 64 道采样观察题和 512 道训练题。两个子集的题目互异，保留源行号和最终数值。`data/manifest.json` 保存原文件和导出数据的 SHA256，原数据许可见 `data/LICENSE-GSM8K`。训练使用题目和最终数值答案。 [固定版本数据源](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data)

模型按提示在最后一行给出 `#### <number>`。奖励只从该行取一个值，使用精确有理数比较，支持整数、小数、简单分数及千分位。解析失败与解析后答错都给 0，报告单独记录可解析数和截断数，便于判断奖励为零的原因。

## 在 4090 上启动

在已有 CUDA PyTorch `2.5.1+cu124` 的环境里安装 `requirements.txt`。把 `MODEL` 指向 Qwen2.5-1.5B-Instruct 的固定版本 `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`。训练脚本会校验权重和 tokenizer 的 SHA256。训练运行目录和模型权重由使用者本地保存。 [Qwen 固定版本](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)

```bash
python -m pip install -r requirements.txt
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir models/qwen2.5-1.5b-instruct
```

在项目根目录运行并使用已准备好的 Qwen 权重。先用 64 题观察采样，再用独立训练题跑 8 个优化步。默认最多生成 256 token。

```bash
export HF_HUB_OFFLINE=1
python -u train_grpo.py probe --model-dir "$MODEL" \
  --max-prompts 64 --run-dir runs/probe-64
python -u train_grpo.py train --model-dir "$MODEL" \
  --max-prompts 64 --steps 8 --run-dir runs/grpo-smoke-8
```

后续可在同一目录从相同 Instruct checkpoint 新开一次训练，目标 64 个优化步，最多尝试 256 道训练题。

```bash
python -u train_grpo.py train --model-dir "$MODEL" \
  --max-prompts 256 --steps 64 --run-dir runs/grpo-64
```

`report.json` 记录全错、有对有错、全对的组数，实际优化步数、显存峰值、耗时、LoRA 张量变化和 checkpoint 的哈希。`first_mixed.json` 保留第一组有对有错的回复和奖励。`groups.jsonl` 逐题记录采样结果，`steps.jsonl` 记录每次优化的梯度范数、样本 KL 估计和裁剪区间统计。

一组奖励如果是 `[0, 1, 0, 1]`，减去平均数 0.5 并除以总体标准差 0.5，就得到 `[-1, 1, -1, 1]`。第一次更新前，当前策略与 rollout 时的旧策略相同，`ratio=1`。这时组平均 loss 可以接近零，各个回答的梯度仍可不同，因而参数可以更新。优先读同一组的奖励、优势、`grad_norm` 和最终 adapter 变化数。

## 单张 RTX 4090 实测

8 次优化更新已经完成。模型探索了 11 道题，每题采样 4 个回答，其中 7 组全错，4 组有对有错，0 组全对。每个有对有错的组执行 2 次参数更新，正好完成 8 步。训练耗时 81.19 秒，PyTorch 峰值已分配显存 4,656.13 MiB，更新了 112 个 LoRA 张量。第 8 步适配器 SHA256 为 `f2e0274e7e55667b19edafa83a6e6a6f5c20b1e00b7f4e33b86aa9151f8ed895`。

第一组有对有错的题 `gsm8k-train-03712`，标准答案为 5，四个奖励是 `[1, 0, 0, 0]`。平均奖励为 0.25，总体标准差约为 0.4330，因此组内优势为 `[+1.7321, -0.5774, -0.5774, -0.5774]`。首步平均 loss 约为 0，裁剪前梯度范数为 0.41692。

44 个训练时生成的回答中，18 个能解析最终答案，6 个判对，2 个达到生成长度上限。得到 0 分的回答可能是数值错误，也可能是最终行解析失败。较少的截断次数不足以解释全部解析失败，应查看 `groups.jsonl` 里的原始回答。短训练按达到目标更新数提前结束，训练过程中策略还会变化。这些计数用于诊断训练信号和解析行为。

同一设置的新训练完成了 64 次更新。107 道训练题中 75 组全错、32 组有对有错。428 个回答中 155 个可解析，49 个按严格奖励判对，34 个达到长度上限。耗时 786.75 秒，峰值已分配显存 4,668.35 MiB，112 个 LoRA 张量发生变化。第 8 步权重的 SHA256 与短跑相同。第 64 步权重 SHA256 为 `903e552e88de4a219078b4bd1331e17ef75f36b9afcfacad1ce50108566bcac5`。

## 答案提取规则对照

固定基座的 64 道采样观察题产生 256 个回答。严格提取能读取其中 110 个，判对 35 个，64 组里有 24 组同时包含正确和错误回答。还有 127 个回答在未达到生成长度上限时无法提取。在贴出的 6 个例子中，更宽的显式规则可提取 5 个，1 个是原规则漏判的正确答案 `108`，另外 4 个仍判错。

`--answer-format explicit` 在原规则基础上支持几种明确的结尾写法，包括 `Answer: 108`、`The answer is 108.`、终末 `\boxed{108}` 及井号和数值分行。判分继续使用精确数值。`audit_rewards.py` 对同一批已生成回答重算两种奖励，先验证 `strict` 能复现原日志，再统计恢复的正确答案以及全错、混合、全对组数的变化。

```bash
python audit_rewards.py runs/probe-64/groups.jsonl --output runs/reward-audit.json
python -u train_grpo.py train --model-dir "$MODEL" \
  --max-prompts 256 --steps 64 --answer-format explicit --run-dir runs/grpo-64-explicit
```

离线重放固定生成结果，用于隔离答案提取的影响。两轮训练固定初始模型、种子、超参数和优化步数。不同奖励会改变哪些组用于更新，也会改变之后采样到的回答。比较达到 64 步需要消耗的题数及耗时，可以了解训练信号利用情况。

| 单卡训练，固定 64 次更新 | 严格提取 | 显式答案提取 |
| --- | ---: | ---: |
| 采样题数 | 107 | 84 |
| 有对有错的组 | 32 | 32 |
| 有对有错组比例 | 29.9% | 38.1% |
| 生成回答数 | 428 | 336 |
| 可提取答案数 | 155 | 191 |
| 用时 | 786.75 秒 | 618.34 秒 |
| 峰值已分配显存 | 4,668.35 MiB | 4,680.91 MiB |

显式答案提取在这次单种子试跑中少采样了 23 道题，耗时下降约 21.4%。两次训练的第一组有对有错的题相同，`gsm8k-train-03712` 的严格奖励为 `[1, 0, 0, 0]`，新奖励为 `[1, 1, 0, 0]`。组内优势因此由 `[1.7321, -0.5774, -0.5774, -0.5774]` 变为 `[1, 1, -1, -1]`。新规则把额外一个回答纳入正优势更新。显式提取第 64 步权重 SHA256 为 `e9e0f9e22047db4f195a0070e5acdb6abba06d2fbf74002b8766e7c38ab042de`。

## 固定测试题上的训练验收

从同一版本的 GSM8K 官方测试集抽取固定 128 题。构建器对全量官方训练集做规范化题面查重，并记录数据哈希和抽样种子 2026。验收比较 Instruct 基线、严格提取的第 64 步 LoRA、显式提取的第 64 步 LoRA。三组用同一提示词、贪心解码和 256 token 上限。统一以显式规则的数值正确数为主要指标，同时记录严格格式下的正确数和截断数。 [GSM8K 官方测试文件](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl)

```bash
python -u verify_grpo.py --model-dir "$MODEL"
```

脚本先检查两份训练记录的配置及适配器哈希。逐组保存结果，重进终端后用同一命令可复用已完成的组。`runs/gsm8k-holdout-128/summary.json` 记录三组得分及逐题修复、回退。

| 模型 | 数值正确 | 严格格式正确 | 可读取答案 | 截断 | 相对基座修复 / 回退 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原始 Instruct | 24/128 | 16/128 | 63/128 | 17/128 | — |
| 严格提取 GRPO | 27/128 | 14/128 | 74/128 | 15/128 | 11 / 8 |
| 显式提取 GRPO | 25/128 | 15/128 | 70/128 | 15/128 | 6 / 5 |

两种奖励得到的适配器分别净增 3 题和 1 题。显式提取相对严格提取修复 7 题、回退 9 题。这次试验中，显式提取更省训练采样和时间。128 题上的结果只支持报告这一组运行的正确数及逐题差异。

## 数学 SFT 接续 GRPO

从固定版 GSM8K 官方训练集另取 512 道题和解法，排除前面 64 道采样观察题和 512 道 GRPO 训练题。`prepare_math_sft.py` 移除解法中的计算器标记，保留原解法、最终答案行和样本源行号。三阶段沿用同一任务提示。SFT 仅监督回答和 EOS，每两条样本累计一次梯度，共 256 次更新，学习率 `1e-4`。

```bash
python -u train_math_sft.py --model-dir "$MODEL" --run-dir runs/math-sft-256
python -u train_grpo.py train --model-dir "$MODEL" --sft-run runs/math-sft-256 \
  --max-prompts 256 --steps 64 --answer-format explicit --run-dir runs/math-sft-grpo-64
```

接续时核对 SFT 适配器的 SHA256、基座哈希及 GSM8K 划分信息，将 SFT LoRA 合并到 BF16 基座。合并后的模型同时作为 GRPO 的初始策略和冻结参考。在它上面初始化一份新的 LoRA 做 64 次 GRPO 更新。最终权重的加载顺序是原始基座、合并数学 SFT 适配器、加载 GRPO 适配器。`initial_math_sft` 保存接续权重和训练数据的哈希。

### 接续训练实测

数学 SFT 读取 512 条参考解法，完成 256 次更新，用时 58.93 秒，峰值已分配显存 4,968.11 MiB。训练样本 `gsm8k-train-06125` 的前后 loss 为 `0.706741 → 0.469976`。SFT 第 256 步权重的 SHA256 为 `7ac0a96bec2c151ada45d64a0cf4d6f188893724c37f908425279467edf48be2`，与接续 GRPO 报告中的 `initial_math_sft.adapter_sha256` 一致。接续 GRPO 第 64 步权重 SHA256 为 `a8eece7b68a808eeed100ed8766940572a2423f6778526c9c8e18056477313a2`。两阶段分别有 112 个 LoRA 张量发生变化。

| 固定显式奖励、64 次 GRPO 优化 | 直接 GRPO | 数学 SFT 后接 GRPO |
| --- | ---: | ---: |
| 采样题数 | 84 | 55 |
| 有对有错的组 | 32 | 32 |
| 有对有错组比例 | 38.1% | 58.2% |
| 可提取答案 | 191/336 | 215/220 |
| GRPO 训练计时 | 618.34 秒 | 277.08 秒 |
| 两阶段训练计时合计 | 618.34 秒 | 336.01 秒 |

按脚本中的训练计时口径，SFT 后接 GRPO 一共少用 282.33 秒，约 45.7%。计时在模型加载后起算，接续 GRPO 的权重合并发生在计时前。这组运行固定了 GRPO 设置，增加了数学 SFT 阶段，反映单个种子的实测训练成本。两组遇到的采样题数和生成结果不同，用固定题集验证正确率。

PEFT 0.15.2 的 `merge_and_unload()` 会移除 LoRA 层，并可能在基座对象上保留 `peft_config` 属性。后续版本的本项目加载器先确认适配层已卸载，再清理该配置。验收时额外检查只有一个接续 GRPO 适配器，并验证禁用它后能精确恢复合并 SFT 模型在探针上的 logits。

### 接续实验确认集

从同一版 GSM8K 官方测试文件抽取另 128 题，排除前次 128 题和官方训练集中的同文题，抽样种子为 2027。四组使用同一提示词、贪心解码、256 token 上限及显式数值判分。四组为 Instruct 基座、直接显式奖励 GRPO、数学 SFT，以及数学 SFT 后接 GRPO。`math_sft_to_sft_grpo` 单独记录加上这一段 GRPO 后在同一批题上的修复和回退。

```bash
python -u verify_math_chain.py --model-dir "$MODEL"
```

四组结果各自保存，可用同一命令继续完成缺失的组。最终对照位于 `runs/math-chain-confirm-128/summary.json`。此次运行的记录已收录到 `results/gsm8k-confirm-128.json`。验收通过了单个 GRPO 适配器检查。关闭该适配器后，固定探针上的 logits 与合并后的 SFT 参考模型精确一致。

| 确认集（128 题） | 数值正确 | 严格格式正确 | 可提取答案 | 截断 |
| --- | ---: | ---: | ---: | ---: |
| 原始 Instruct | 33（25.78%） | 15 | 71 | 11 |
| 直接 GRPO | 28（21.88%） | 13 | 63 | 16 |
| 数学 SFT | 74（57.81%） | 74 | 126 | 2 |
| 数学 SFT → GRPO | 77（60.16%） | 77 | 127 | 1 |

这次固定协议下，数学 SFT 相对基座修复 50 题、回退 9 题，净增 41 题。使用本实验判分器时，SFT 还提高了可提取率并减少截断，数值正确率同时反映解答与输出格式的变化。接续 GRPO 相对 SFT 修复 5 题、回退 2 题，净增 3 题（2.34 个百分点）。直接 GRPO 相对基座净减 5 题。以上是单次训练和一个固定确认子集的结果。

## 复跑种子与扩大数学 SFT 预算

第一组从已有的 512 题数学 SFT 权重出发，将 GRPO 联合随机种子由 42 变为 43。该种子同时控制 LoRA 初始化、训练题顺序和生成抽样，其他 GRPO 设置保持和原 64 步试验一致。

第二组包含原来的 512 道 SFT 题及 1,536 道新增题，合计 2,048 道。样本继续来自固定版本的 GSM8K 官方训练集，排除 GRPO 题和采样观察题，沿用原模板与长度过滤。SFT 每步 2 道题，预算由 256 次提高到 1,024 次更新，数据量和 SFT 步数一起增加。两次 64 步 GRPO 都从同一份 2,048 题 SFT 权重出发，分别使用种子 42 和 43。

| 模型 | SFT 题数 | SFT 优化步数 | GRPO 优化步数 | GRPO 种子 |
| --- | ---: | ---: | ---: | ---: |
| `sft512` | 512 | 256 | 0 | — |
| `sft512_grpo42` | 512 | 256 | 64 | 42 |
| `sft512_grpo43` | 512 | 256 | 64 | 43 |
| `sft2048` | 2,048 | 1,024 | 0 | — |
| `sft2048_grpo42` | 2,048 | 1,024 | 64 | 42 |
| `sft2048_grpo43` | 2,048 | 1,024 | 64 | 43 |

六组统一比较同一批 128 道官方测试题，抽样种子为 2028，排除前两批留出题及所有官方训练题。所有组采用同一套判分、贪心解码和 256 token 上限。`training_costs` 记录采样题数、训练计时和显存，`comparisons` 记录逐题修复与回退。

```bash
python -u run_scaling.py --model-dir "$MODEL"
python -u run_sft2048_seed43.py --model-dir "$MODEL"
```

第一条实验命令的报告保存在 `runs/scaling-holdout-128/summary.json`。第二条复用前五组结果，补跑 2,048 题方案的种子 43，将六组报告写到 `runs/scaling-holdout-128-seed43/summary.json`。重跑时会复用已完成的训练和评测，保留尚未完成的训练目录供排查。

### 扩大预算实测

| 新确认集（128 题） | 正确数 | 正确率 | GRPO 实际采样题数 | 训练计时合计 |
| --- | ---: | ---: | ---: | ---: |
| 512 题 SFT | 77 | 60.16% | — | 58.93 秒 |
| 512 题 SFT → GRPO，种子 42 | 81 | 63.28% | 55 | 336.01 秒 |
| 512 题 SFT → GRPO，种子 43 | 78 | 60.94% | 44 | 291.94 秒 |
| 2,048 题 SFT | 73 | 57.03% | — | 240.79 秒 |
| 2,048 题 SFT → GRPO，种子 42 | 83 | 64.84% | 45 | 485.68 秒 |
| 2,048 题 SFT → GRPO，种子 43 | 77 | 60.16% | 47 | 484.32 秒 |

- **种子复跑。** 相对各自的 SFT 起点，512 题组的两个 GRPO 种子分别净增 4 题和 1 题，2,048 题组分别净增 10 题和 4 题。2,048 题组的种子 43 相对纯 SFT 修复 6 题、回退 2 题。相对同一预算下的种子 42，种子 43 修复 4 题、回退 10 题，净少 6 题。
- **训练预算对照。** 2,048 题纯 SFT 比 512 题纯 SFT 净少 4 题。对比两条完整训练链路，扩大 SFT 预算时种子 42 多对 2 题，种子 43 少对 1 题。两次观察到的变化方向不同。这里一起改变了 SFT 数据量和更新步数。

四份 GRPO 适配器的加载均通过参考 logits 校验。2,048 题组两次 GRPO 的 SFT 起点哈希都与第 1,024 步 SFT 权重一致。训练计时起算点在模型加载或权重合并后。结果来自这一批 128 道题及两个 GRPO 种子。详见[种子 43 训练与对照记录](results/gsm8k-scaling-seed43-128.json)。

### 扩大留出集复核

从 GSM8K 官方测试集排除三批已经评过的 128 道题，余下 935 道。`remaining_holdout/manifest.json` 记录数据版本和排除集合的哈希。评测前核对六组权重与 128 题实验完全一致，沿用贪心解码、256 token 上限和原判分器。逐模型保存预测，可从已完成的模型继续。

```bash
python -u verify_remaining_holdout.py --model-dir "$MODEL"
```

结果写入 `runs/gsm8k-remaining-holdout/summary.json`，记录六组正确数和逐题修复、回退。

| SFT 训练预算 | 纯 SFT | SFT → GRPO，种子 42 | SFT → GRPO，种子 43 |
| --- | ---: | ---: | ---: |
| 512 题 | 561/935 | 557/935（−4） | 559/935（−2） |
| 2,048 题 | 565/935 | 569/935（+4） | 561/935（−4） |

括号为相对同一份 SFT 起点的净变化。本次四组 GRPO 对照的变化介于 −4 和 +4 题，即 ±0.43 个百分点。2,048 题组中，种子 42 修复 35 题、回退 31 题，种子 43 修复 32 题、回退 36 题。128 题实验中四组均有净提升，935 题复核只在一组观察到净提升。详见[六组评测与配对计数](results/gsm8k-remaining-935-summary.json)。

## 单卡 GRPO 分段耗时

从同一份 512 题 SFT 权重出发，沿用原来种子 42 的配置，复跑到第 32 步。开启 `--profile` 后，以同步 CUDA 的墙钟时间分别记录 rollout、奖励与优势、旧策略和冻结参考策略的 log probability、当前策略前向和反向、优化器及 checkpoint 保存。Rollout 计时包含模板、分词、生成与解码。分段同步会引入额外等待，计时用来定位同一次运行的瓶颈。对照脚本核对两份报告的训练设置和权重文件，并注明第 32 步哈希是否一致。

```bash
python -u train_grpo.py train --model-dir "$MODEL" \
  --sft-run runs/math-sft-256 --answer-format explicit --max-prompts 256 \
  --steps 32 --seed 42 --profile --run-dir runs/math-sft-grpo-profile-32
python summarize_grpo_profile.py --original runs/math-sft-grpo-64/report.json \
  --profiled runs/math-sft-grpo-profile-32/report.json
```

在 RTX 4090 上，32 次更新共耗时 142.09 秒，峰值显存分配约 4.02 GiB。27 道题各生成 4 条回答，累计生成 10,097 个 token。Rollout 耗时 123.63 秒，占 87.0%，平均每秒生成 81.67 个 token。策略前向与反向耗时 13.64 秒（9.6%），旧策略与参考策略打分合计 4.59 秒（3.2%）。

27 组回答中，16 组有对有错，每组做 2 次更新。另 11 组的组内奖励相同，生成依然花费时间，但该实现跳过这些组的更新。第 8 步和第 32 步的 LoRA 权重 SHA-256 与原训练报告一致。性能数字适用于本次同步计时配置。详见[原始训练和计时报告](results/grpo-phase-profile-32.json)。
