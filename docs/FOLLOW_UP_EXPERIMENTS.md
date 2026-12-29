# 论文补充实验

在 `jupyter/` 目录中使用项目原有的 `hongyi` 环境。各实验可以独立运行。以下命令只显示计划，不读取研究数据、不创建结果文件、不训练模型。

```bash
python script/pre_disclosure.py --dry-run
python script/shuffled_parent.py plan
python script/additional_significance.py --dry-run
python script/lsm_cv_summary.py --dry-run
python script/idle_gpu_queue.py plan
```

默认输入和输出均以项目根目录 `jupyter/` 为基准。从其他目录调用时可使用脚本的绝对路径。显式传给 `--output-dir` 的相对路径以当前工作目录为基准。环境安装与原论文预测文件的生成顺序见 [README](../README.md#running)。

## 1. 首次自述之前的预测表现

已完成 13 个配置的[评估与结果核对](PRE_DISCLOSURE_RESULTS.md)，可查看[汇总图](figures/fig_pre_disclosure.pdf)。

**研究问题**　对同一位用户，模型是否在正文第一次匹配到自述表达之前就触发了报警？在两类用户上都截断历史后，召回率和误报率各是多少？

### 输入和执行

- 使用 `Results/v2/{train,test}.csv` 的用户本人正文 `body`，按原流程处理时间顺序。标题和父帖均不参与匹配。
- 对每个配置读取 `models/v2/cv_all/<config>/r<repeat>_k<fold>.pkl`。每折都沿用原模型、训练数据和在内层交叉验证中选定的阈值与连续帖数。这里评估冻结系统在截断历史上的表现，无须重新训练。
- 默认评估论文中的 13 个配置、3 次重复和每次 5 个外层折。缺少任意指定折，或测试用户、标签、序列长度、预测概率、报警参数不一致时会停止。旧的预测缓存没有逐帖 ID，无法识别保持长度不变的正文或顺序变化。应使用生成预测时的同一版清洗表。

准备好运行时，执行以下命令。第一条执行完整评估，第二条是可选的小范围示例，单独保存。

```bash
python -u script/pre_disclosure.py
python -u script/pre_disclosure.py --configs only_PHQ ft_logit tfidf_lr context_only \
    --patterns original --horizons 1 10 100 --output-dir Results/v2/pre_disclosure_subset
```

主分析用论文附录 E 的 `original`，敏感性分析用附录 F 的 `expanded`。两套规则来自 `script/disclosure_patterns.py`，与已有错误分析共享。扩展规则来自事后分析。首次匹配是可复现的文本标记，可能漏掉更早的自述，也可能误匹配他人经历。它无法确定实际确诊、发病或首次披露的时间。

### 截断规则

令首次匹配的帖子序号为 m，从 1 开始计数。两类用户遵循相同规则。

| 情况 | 保留的帖子 | 如何计入提前报警 |
|---|---|---|
| m > 1 | 第 1 至 m−1 帖 | 第 k 个连续达标的帖子必须早于 m |
| m = 1 | 0 帖 | 全用户指标按未报警计入，排名指标排除 |
| 全程未匹配 | 全部帖子 | 计入截断后的总体指标，单列未匹配组，不进入提前比例分母 |

例如第 5 帖首次匹配，模型在第 4、5 帖连续达标且 k=2，则第 5 帖才报警。它归入同帖报警，截断后无报警。现有模型和历史统计均只读取当前及之前的帖子，因而可以直接截取保存的逐帖预测。

### 结果

默认目录为 `Results/v2/pre_disclosure/`。重复执行会更新该目录的同名汇总表。需要保留多个方案时请设置 `--output-dir`。

| 文件 | 阅读方法 |
|---|---|
| `timing.csv` | 主分析看 `pattern=original`、`label=1` 的 `majority_before / n_matched`。三次中至少两次严格提前才计入。分母包括首帖匹配和漏报用户。`mean_before/on/after/no_alarm` 是各类人数在重复间的均值。`median_lead_posts` 只汇总提前报警的用户与重复组合。另看 `label=0` 的对照组。 |
| `summary.csv` | 同一批用户的完整历史 `full`、截断历史 `pre_match` 及配对差值 `pre_minus_full`。联合报告 recall、fpr、F1、F_latency、median_delay，避免仅按提前比例排序。`first_match_rule` 是首次匹配即报警的参考规则。 |
| `horizons.csv` | 在至少有一条可用帖子的同一批用户上比较完整峰值和截断峰值。`at_n` 仅纳入截断后至少有 n 帖的用户，取第 n 帖的分数，报告两类覆盖率、ROC-AUC、平均精确率、召回率与误报率。各 n 的人群可能不同。 |
| `metadata.json` | 配置、规则、截断口径、观察长度、随机种子和重复次数。 |

默认按标签分层抽取 2,000 份用户样本，同一抽样内汇总各次重复。报警指标和提前比例给出 95% 百分位区间，`--boot 0` 可关闭区间。无定义的统计量留空。截断长度取决于用户的表达方式，正负类的可观察时长可能不同，解释全历史差值时要同时报告固定长度结果和覆盖率。

## 2. 打乱父帖的 LSM 对照实验

**研究问题**　保留评论、作者、帖子顺序、可用父帖的位置和各分区内父帖频数后，真实回复配对能否提高模型表现？

### 设计

默认使用 `only_LSM`（原始计数）和 `only_LSMX_no_par`（词频对齐及有方向的差值）。主比较可选用 `only_LSM` 的 real − random 在 PR-AUC 上的差值，同时查看长度和话题对照。可通过 `--configs` 选择内容、功能词、代词子组或不含 RE 的 42、74 维组合，详见 `python script/shuffled_parent.py --help`。

| `--modes` | 父帖配对 |
|---|---|
| `real` | 保留真实父帖，重建后的特征必须与现有缓存一致 |
| `random` | 在同一分区内随机置换符合条件的父帖 |
| `length` | 优先在父帖 LIWC token 数完全相同的组内置换 |
| `topic` | 优先在父帖主题簇内置换，每个分区单独对去重后的父帖做英文 TF-IDF 和 MiniBatchKMeans |

- 先按论文的种子划分外层用户。外层训练集再按内层五折的留出用户各建一个置换池，外层测试用户单独成池。各池独立置换，每个符合条件的父帖位置恰好用一次。内层用于早停的子集沿用原流程，未另设供体池。
- 仅打乱有父帖的评论。置换后父帖 ID 必须改变，提供父帖的原评论须由另一位用户撰写。能从目标用户的帖子中识别父帖作者时，也排除接收者本人的帖子。若分区整体无法满足约束则报错。长度或主题组内不足时会在同一分区内修复，记录最终不匹配比例。
- 话题代理使用最多 8,192 个词，去除英语停用词。每 20 条有可用词的不同父帖增加一个簇，上限 32 个，少于两个簇时归为一组。无可用词单列为 0 组。应查看有效簇和回退情况，尤其警惕所有文本落入同一组。该对照只能近似控制主题。
- 每种条件重算当前 LSM 或 LSMX、累积均值、变化量等所需历史特征，使用相同训练划分和模型种子，分别训练并重新选择报警参数。同折不同特征配置共用同一置换。置换种子与模型种子分开。
- 这是离线对照。其他用户的父帖可能在日历时间上更晚。真实对话中也可能已有跨分区的父帖作者。主题簇由各自分区内的无标签父帖构建，只用于置换。差异反映保留真实配对的预测价值，仍可能包含话题、词汇重叠或回复选择等因素。

### 输入和执行

需要原有 `Results/v2/{train,test}.csv`、`Features/v2/{train,test}_features.pkl` 和 `Results/v2/liwc/{train,test}_{body,parent}.fullframe.pickle`。使用已提取的 LIWC 计数，无须再运行词典或下载编码器。

以下命令**会读取真实数据**。建议先用 `audit` 查看第一折的配对质量。它会重建特征，话题模式会做无监督聚类，既不训练序列模型，也不写结果。默认完整训练量为 15 个外层折 × 4 种配对 × 2 个配置 × 5 个内层模型，共 600 次序列模型拟合。

```bash
python -u script/shuffled_parent.py audit --shard 0 15
python -u script/shuffled_parent.py train --device cuda:0
python -u script/shuffled_parent.py summarize
```

可用以下命令分摊同一组训练，两条分别运行在对应 GPU 上。全部完成后只汇总一次。

```bash
python -u script/shuffled_parent.py train --device cuda:0 --shard 0 2
python -u script/shuffled_parent.py train --device cuda:1 --shard 1 2
```

`--shard I N` 选择索引模 N 等于 I 的外层折。重启会校验并沿用已完成折，`--force` 可重做所选折。训练和汇总保持相同的 `--configs`、`--modes`、`--repeats` 和 `--seed`。汇总要求真实配对和至少一种置换，任何所选折缺失都会中止。若更换源数据或修改特征计算逻辑，请重建相关缓存后重做全部对应折。

### 结果和检查

- 逐折预测仅保存在 `models/v2/shuffled_parent/seed_<seed>/<config>/<mode>/`，与论文的 `models/v2/cv_all/` 隔离。此处含用户 ID 和逐帖概率，请保留在本地。
- 汇总写入 `Results/v2/shuffled_parent/seed_<seed>/`，默认种子为 2026。同一种子的再次汇总会更新同名文件。
- 先查 `diagnostics.csv`。置换条件下 `n_moved` 应等于 `n_eligible`，`n_same_parent_id`、`n_same_child_user`、`n_own_parent` 应为 0。检查 `n_same_parent_text`、`n_cross_partition_parent_author`、`fallback_rate`、`exact_length_rate`、`p95_abs_token_gap`、`topic_match_rate`、`n_empty_topic` 和 `n_single_topic_pools`。
- `summary.csv` 给出各条件的 ROC-AUC、PR-AUC、AUC@10、AUC@100、F1、延迟加权 F1 与报警延迟。沿用论文口径，短于观察长度的历史在 AUC@n 中取最后一帖。
- `pairs.csv` 给出同配置的真实配对减去各置换条件，延迟差为负表示真实配对更快。默认 2,000 次用户配对 Bootstrap，各指标分别在本次汇总的全部比较中做 Holm 校正。先确定比较集合再解读显著性。置换使用户间产生依赖，区间仅描述给定训练和置换后的预测差异。可更换 `--seed` 检查方向稳定性，避免将多次置换当成新用户。
- `metadata.json` 记录汇总范围。两个实验仅用于离线研究，汇总表不含帖子正文、用户 ID 或逐帖预测。

## 3. RQ3 补充配对检验

[完整结果与图表](ADDITIONAL_SIGNIFICANCE_RESULTS.md)覆盖 PHQ、34 维组合、42 维组合和 Adapter 的五组事后比较。使用完整历史的留出预测，独立于首次匹配前评估。五组比较按指标分别做 Holm 校正，保留原论文的 22 组检验。

在 `jupyter/` 下执行以下命令，使用 CPU。默认读取 `Results/v2/{train,test}.csv` 中的用户和标签列以及 `models/v2/cv_all/` 下的 60 份逐折预测。缺少指定折、用户与预期划分不符或预测长度错误时会停止。

```bash
python -B -u script/additional_significance.py --repeats 3 --boot 2000
python -B script/docs/plot_additional_significance.py
```

输出在 `Results/v2/additional_significance/`。重跑会更新同名汇总文件，其他方案可指定 `--output-dir`。绘图脚本读取默认目录。原 `cv_significance.py --configs` 只筛选已有比较的配置，运行它会更新原始汇总，不能代替上述补充检验。

## 4. PHQ + LSM 消融

在完整历史上比较加入 LSM 后的预测和已保存的 `only_PHQ` 基线。两个配置分别是 `lean_PHQ_plus_LSM`（36 维）和 `lean_PHQ_plus_LSMX_no_par`（68 维）。沿用相同的用户划分、训练种子和报警参数选择流程。每个配置 3 次重复，每次 5 个外层折，每折 5 次内层拟合，共 150 次新拟合。

队列会执行以下两条命令。手动复现时请先确认 GPU 空闲，避免与队列重复运行。

```bash
python -B -u script/cv_all.py --configs lean_PHQ_plus_LSM lean_PHQ_plus_LSMX_no_par --repeats 3 --device cuda:0
python -B -u script/lsm_cv_summary.py --boot 2000
```

逐折预测位于 `models/v2/cv_all/<config>/`。汇总前校验 30 份新增预测和 15 份基线预测的用户、标签和序列长度。结果在 `Results/v2/lsm_cv_ablation/`，包含 `summary.csv`、`pairs.csv` 与记录预测文件指纹的 `metadata.json`。差值按组合减去 PHQ 计算。按标签分层做 2,000 次用户配对 bootstrap，每个指标的两项探索性比较单独做 Holm 校正，保留论文原有汇总。

## 空闲 GPU 队列

按实验清单的顺序，先执行第 4 项消融及汇总，再执行第 5 项完整父帖置换及汇总（方法见本文第 2 节）。后者使用两种配置、四种配对和种子 2026，共 600 次新拟合。每一项的汇总都用 CPU。队列正常完成后自动退出。

在有 `atd` 和 `nvidia-smi` 的 GPU 主机上用 `hongyi` 环境执行。队列记录当前解释器和绝对脚本路径，使用项目默认输入目录。只在没有运行中的队列时使用 `enqueue`。查看状态和日志无需再次提交。

```bash
python -B script/idle_gpu_queue.py enqueue
python -B script/idle_gpu_queue.py status
tail -n 20 Results/v2/gpu_queue/queue.log
```

- 每 30 秒采样一次，同一张卡连续 3 次已用显存 ≤ 512 MiB、利用率 ≤ 5% 且没有可见计算进程才启动。训练进程只可见一张卡。启动前后仍有其他用户加入的可能，队列不独占 GPU。
- 若检测到其他计算进程，队列终止自己的训练进程并重新等待。某些主机隐藏进程信息，所以每次外层拟合前也会检查内存。在已有 CUDA 上下文时，清空缓存后允许最多 2 GiB 的 PyTorch 分配器外显存，以容纳上下文和库。GPU 查询失败时重新等待。
- `Results/v2/gpu_queue/status.json` 记录主机、时间、阶段和状态。等待时每张卡的读数依次为 UUID、已用显存（MiB）、利用率（%）。训练时可从日志查看已完成折。训练和汇总脚本报错时状态为 `failed`，先查看日志。
- 暂停用 `touch Results/v2/gpu_queue/STOP`。等状态为 `stopped` 后，将该标记移走再执行 `enqueue`。主机重启后也需要重新提交。已完成阶段按 `.done` 跳过，训练以配置、配对条件和外层折为单位续跑，未写完的折重新计算。恢复时保持数据、代码和参数一致。

## 合成测试

以下命令只使用合成样本。集成测试用模拟预测替代序列训练。

```bash
python -B tests/test_pre_disclosure.py
python -B tests/test_parent_shuffle.py
python -B tests/test_shuffled_parent.py
python -B tests/test_additional_significance.py
python -B tests/test_lsm_cv_summary.py
python -B tests/test_idle_gpu_queue.py
```
