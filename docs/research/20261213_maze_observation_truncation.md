# Maze 观测截断与训练、推理输入格式统一

## 1. 问题描述

NanoJev 训练集的 653 条 Maze 状态中，630 条带有历史事件。这 630 条都超过了当前的 512 token 上限，**截断后没有一条能保留首个完整的历史事件**。其中 475 条只读到了第一条事件的一部分，155 条连事件内容都没读到。5×5 局部地图在全部 653 条记录中都完整可见。

以 `unified/hard/train.jsonl` 第 3 行为例。智能体从 `(1,5)` 连续向西走了两步，到达 `(1,3)`。原始状态长 598 token，保留前 512 token 后，文本结尾停在第一步的 `terminated` 字段中间。

```text
..."next_position":[1,4],"collision":false,"collision_reason":null,"terminated":f
```

最近的第二步位于截断点之后。模型仍能从当前位置、局部地图和已探索的边推断部分信息，但无法直接读到这两步的完整顺序和结果。

## 2. 问题分析

### 2.1 截断发生在哪里

| 阶段 | 原始格式的处理流程 | 影响 |
|---|---|---|
| 离线训练与评估 | [MazeTask.load_split](../../src/decrl/envs/maze.py) 读取 NanoJev 的 `row["state"]` | 直接使用数据集提供的长文本 |
| 在线推理 | [serialize_observation](../../src/decrl/envs/maze_env.py) 生成相似的长文本，[MazePolicy.predict](../../src/decrl/demo/maze.py) 默认使用 512 token | 修改训练端的长度或格式后，Demo 需要同步配置 |
| 分词 | [prepare_decision_batch](../../src/decrl/model/decision_batch.py) 分别编码状态、问题和候选 | 每段各有长度上限。当前 tokenizer 从右侧截断，状态末尾的历史最先丢失 |
| 状态表示 | [DecisionModel._encode](../../src/decrl/model/model_decision.py) 取最后一个有效 token 的隐藏向量 | 过长状态的最后一个有效位置可能落在 JSON 字段或边编码中间 |

训练和 Demo 都调用 `MazeTask.build_request()`，但原始状态文本来自两个入口。两侧使用 `raw` 格式时都存在历史截断。共享格式转换入口可以让同一观测在两侧得到一致的输入。

### 2.2 按地图尺寸定位信息损失

使用项目的 `load_tokenizer()` 对 `NanoJev-Data/unified/hard` 中 `family_id == "unified_maze"` 的状态分词。原始长度按单条状态统计，排除批内填充。再以 `max_length=512` 和 `truncation=True` 编码，根据 `offset_mapping` 检查最后一个有效 token 覆盖的字符位置。

| 训练地图尺寸 | 记录数 | 原始长度超过 512 | 边记忆未完整保留 | 局部地图未完整保留 |
|---|---:|---:|---:|---:|
| 8×8 | 492 | 470 | 0 | 0 |
| 16×16 | 79 | 78 | 70 | 0 |
| 50×50 | 82 | 82 | 82 | 0 |
| 合计 | 653 | 630 | 152 | 0 |

8×8 的主要损失是最近动作序列。大地图还可能丢失整行边记忆，按行号从小到大的排列会优先保留地图上方的记录。第 4 节比较了两种状态格式下的完整回合表现。

## 3. 解决方案

新增 `compact` 状态格式，默认使用 `raw` 以兼容旧权重。本轮只改变模型收到的 `DecisionRequest.state`，固定问题、候选及顺序、监督标签、模型结构和推理策略。

### 3.1 用固定字段表示当前状态

同一条训练样本压缩后需要 **206 token**。下面是完整的状态输入。

```text
pos=(1,3) goal=(3,3) delta=(2,0) left=30/32 size=8
map A=agent #=wall .=open X=outside
XXXXX
#####
..A..
.####
.#...
here N=untried E=open S=untried W=untried
recent(old->new) W-move W-move
edges tried/open hex N1 E2 S4 W8 00=unknown x=repeat
full
0:00x8
1:00x3,22,aa,88,00x2
2:00x8
3:00x8
4:00x8
5:00x8
6:00x8
7:00x8
```

- **坐标与预算**。按行、列记录当前位置和目标位置。`delta` 等于目标坐标减当前位置，行差为正表示向南，列差为正表示向东。`left` 是剩余步数与总预算。绝对坐标便于对齐候选描述和边记忆。
- **地图与方向记忆**。保留以 `A` 为中心的 5×5 地图，按北、东、南、西固定顺序记录当前格各方向的尝试状态。`untried` 只表示尚未尝试，该方向可能是墙。
- **事件摘要**。按时间从旧到新保留最近 8 次尝试。每条用方向首字母与结果表示，例如 `E-move`、`N-wall`、`S-outside`、`W-back`。用 `verified_edge_reposition` 识别环境回退，空历史写 `-`。省去逐条重复的坐标、字段名和终止标志。
- **边记忆**。沿用已尝试和已走通的两位十六进制掩码及游程编码。每行从绝对行号开始，`00` 表示尚无证据，`00x8` 表示连续 8 个未知格。仅使用公开观测中的已探索边。

### 3.2 按实际 token 数控制边记忆长度

1. 先生成包含完整边记忆的 `full` 文本，用训练所用的 tokenizer 计算未截断长度。若在预算内，直接使用。
2. 超预算时，先解开边记忆的游程编码，以当前位置为中心取半径 4 的窗口（最多 9×9），按实际地图边界裁剪，再逐行重新编码。保留绝对行号，用 `partial cols=起始列..结束列` 标记包含的列范围，便于区分局部记录和完整记录。
3. 再次分词检查。若新样本仍超预算，逐级缩小半径，优先保留坐标、预算、5×5 地图、方向记忆和事件摘要。若最小格式仍超限，报告样本标识和所需长度，避免截出半个字段。

仅缩短说明和历史、保留全部边记忆时，训练集仍有 94 条超限。其中 12 条为 16×16，82 条为 50×50。这些记录采用局部窗口会舍弃较远的边信息。全部 492 条 8×8 训练记录都能保留完整边记忆。

### 3.3 代码修改位置

训练、评估和 Demo 共用 [MazeTask.prepare_batch](../../src/decrl/envs/maze.py)。[compact_state](../../src/decrl/envs/maze_observation.py) 根据实际 tokenizer 和长度预算转换状态。

```python
def prepare_batch(self, requests, tokenizer, *, max_length):
    if self.observation_format == "compact":
        requests = [
            replace(req, state=compact_state(req.state, tokenizer, max_length))
            for req in requests
        ]
    return prepare_decision_batch(requests, tokenizer, max_length=max_length)
```

1. 在 [MazeTask](../../src/decrl/envs/maze.py) 中增加 `observation_format` 和共享转换方法。`compact_state()` 解析原始观测，复用现有坐标和局部地图解析逻辑，按第 3.1 节格式输出。先用原始状态计算 `maze_risk_levels()`，再在组批时替换状态文本，避免压缩格式破坏标签解析。
2. 将 `MazeTask.collate_batch()` 改为实例方法，通过 `self.prepare_batch()` 组批。训练和离线评估都已有 `task.collate_batch` 调用点。Demo 将同一个 `MazeTask` 配置传入 `MazePolicy`，在 `predict()` 中也走上述方法。通用的分词和掩码逻辑继续由 `prepare_decision_batch()` 负责。
3. 训练、评估和 Demo 均支持 `--observation-format raw|compact` 和 `--max-length`，默认值分别为 `raw` 和 512。训练时显式传入的 `--output-dir` 优先，省略时原始格式写入 `checkpoints/`，压缩格式写入 `checkpoints/obs_compact/`。评估和 Demo 需指定配套的格式和权重路径。

### 3.4 验收检查

- 给离线与在线入口提供同一条原始观测，逐项比较压缩文本及去掉 padding 后的 `state_ids`。覆盖空历史、撞墙、越界、回退和满 8 条历史。
- 比较两种格式的候选 ID 和顺序、有效候选掩码、Choice、Noul、Score 标签。检查代码仅使用当前可见信息。
- 用 8×8、16×16、50×50 的样本检查边记忆重编码。完整模式逐格匹配原始记录，局部模式逐格匹配窗口及绝对坐标。检查所有状态在分词器自动截断前已经满足长度预算。

## 4. 解决前后效果对比

### 4.1 分词实测

正式实现与原型的压缩文本在五个数据划分上逐条一致。原始组与压缩组的候选顺序、掩码、问题和三类标签逐项一致。下表的“局部边记忆”列统计从 `full` 切换到 `partial` 的条数。长度单位为 token。

| 数据划分 | 样本数 | 原始中位数 | 原始超限数 | 压缩中位数 | 压缩最大长度 | 局部边记忆 | 压缩超限数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 653 | 1,089 | 630 | 258 | 511 | 94 | 0 |
| dev | 215 | 1,099 | 208 | 261 | 507 | 50 | 0 |
| calibration | 188 | 1,097.5 | 182 | 266 | 506 | 34 | 0 |
| test | 211 | 1,100 | 206 | 263 | 506 | 44 | 0 |
| ood | 202 | 1,284.5 | 201 | 322 | 503 | 72 | 0 |

另用 `MazeEnv` 的 `normal` 难度、种子 0–15 检查在线序列化结果。每次取第一个候选，遇到强制回退按环境指定方向走。共收集 449 条有候选的决策状态，原始格式有 433 条超限，压缩后最长 303 token，全部保留完整边记忆。这一步用于检查在线输入长度。

### 4.2 只改变状态格式的对照实验

以 [前一轮标签实验](20261213_nanojev_expert_action_label_noise.md#4-解决前后效果对比) 中通关率最高的原始 SFT 为基线。两组显式指定 `--choice-mix-alpha 0`，从同一份 `full_sft_768.pth` 分别训练。固定随机种子 42、8 个 epoch、batch size 32、学习率 3e-4、最大长度 512，均按原始 dev Choice CE 保存最优权重。

两组各使用一张 A800。raw 选中第 6 轮权重（dev Choice CE 0.8919），compact 选中第 8 轮（0.8903）。重训的 raw 权重与上一轮原始 SFT 的 SHA-256 一致。

离线评估使用 test 集的 211 条 Maze 样本。在线使用 8×8 迷宫、`normal` 难度、种子 0–511、每局 32 步，按 Choice 贪心选择全部未尝试方向中的一个。可避免碰撞率与共同岔路口选对分支比例沿用前一轮的配对统计口径。共同岔路口的集合取决于两组实际到达的位置。

下列命令分别训练两组，并用 compact 权重运行离线评估和浏览器 Demo。

```bash
python -m decrl.trainer.train_decision_sft --choice-mix-alpha 0 --observation-format raw --output-dir checkpoints/obs_raw
python -m decrl.trainer.train_decision_sft --choice-mix-alpha 0 --observation-format compact --output-dir checkpoints/obs_compact
python -m decrl.evaluator.eval_decision_sft --split test --observation-format compact --checkpoint checkpoints/obs_compact/decision_sft_768.pth
python -m decrl.demo.maze --observation-format compact --checkpoint checkpoints/obs_compact/decision_sft_768.pth
```

| 状态格式 | Choice CE | Choice Top-1 | 可避免碰撞率 | 共同岔路口选对分支比例 | 通关率 | 每百步碰撞数 | 成功回合平均步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw | 0.8604 | 67.30% | 47.88% | 65.79% | 26.76% | 51.11 | 26.40 |
| compact | 0.8585 | 65.88% | 48.67% | 64.88% | 21.68% | 51.59 | 26.40 |

### 4.3 配对回放分析

两组共完成 1,024 局。按种子回放全部动作后，逐项核对了通关、碰撞和步数。raw 的 512 条轨迹与上一轮原始 SFT 完全一致。

| 同一地图上的结果 | 地图数 |
|---|---:|
| 两组都通关 | 92 |
| 仅 raw 通关 | 45 |
| 仅 compact 通关 | 19 |
| 两组都超时 | 356 |

compact 在 19 张 raw 未通过的地图上通关，同时在 45 张 raw 能通过的地图上超时。通关数从 137 降至 111，净少 26 局，通关率下降 **5.08 个百分点**。两组各自的成功回合平均步数四舍五入后均为 26.40 步。只比较两组都通过的 92 张地图，raw 平均用 25.72 步，compact 平均用 26.20 步。

在至少有一个可通行候选的决策中，raw 发生 5,927 次碰撞（共 12,379 次决策），compact 发生 6,107 次（共 12,548 次决策）。回放时使用完整地图计算到出口的最短距离，在两组都实际选择过分支的 1,213 个最短路径岔路口上，raw 首次选对 798 次，compact 首次选对 787 次。完整地图只用于事后统计。

### 4.4 起点相同、相邻可通行方向不同的实验分析

构造了 1556 对起点相同、相邻可通行方向不同的游戏进行比较。

| 指标 | 原始格式 | 压缩格式 |
|---|---:|---:|
| 地图变化后首步动作发生改变 | **0/1556** | **0/1556** |
| 首步碰撞次数 | 323/512 | 323/512 |
| 首步选择向西 | 149/512 | 291/512 |
| 首步选择向南 | 93/512 | 10/512 |

可以看到，压缩后模型出现了更明显的向西偏好。

使用训练好的 checkpoint 进行推理，得到以下概率。

| 模型 | 地图 | 北 | 东 | 南 | 西 |
|---|---|---:|---:|---:|---:|
| 原始 | Seed 125 | 5.60% | 26.50% | **34.41%** | 33.48% |
| 原始 | Seed 384 | 5.62% | 26.45% | **34.43%** | 33.51% |
| 压缩 | Seed 125 | 4.87% | 24.02% | 28.42% | **42.69%** |
| 压缩 | Seed 384 | 4.79% | 24.07% | 28.47% | **42.67%** |

这说明两种格式下训练得到的模型，在这些状态上都**没有**表现出应有的地图感知能力

## 5. 总结

| 指标 | 原始格式 | 压缩格式 | 变化 |
|---|---:|---:|---:|
| Token 中位数 | 1089 | 258 | ↓ 76.3% |
| 训练样本截断数 | 630 | 0 | 明显改善 |
| Choice CE | 0.8604 | 0.8585 | 略有改善 |
| Choice Top-1 | 67.30% | 65.88% | ↓ 1.42 pp |
| 可避免碰撞率 | 47.88% | 48.67% | ↑ 0.79 pp |
| 岔路选择正确率 | 65.79% | 64.88% | ↓ 0.91 pp |
| **通关率** | **26.76%** | **21.68%** | **↓ 5.08 pp** |

compact 将训练状态的长度中位数从 1,089 降到 258 token，五个数据划分的 1,469 条观测都能容纳在 512 token 内。尽管 test Choice CE 略有降低，可避免碰撞率升高了 0.79 个百分点，共同岔路口选对分支的比例也有所下降。本轮以通关率为主指标，raw 表现更好。

本轮每组使用一个训练种子。compact 同时改变了说明文本、相对坐标、历史表示和大地图的边记忆范围，结果反映这套格式的综合影响。仅凭本轮实验无法确定哪一项导致通关率下降，也无法单独判断保留历史的收益。
