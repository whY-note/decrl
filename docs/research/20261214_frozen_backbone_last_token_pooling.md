# 冻结 Backbone 与最后一个 Token 特征提取的问题及改进方案

## 问题背景

第 1–10 节保留实验前的问题分析和候选设计。第 11–12 节记录实际实现及评测结果。

原始模型使用以下方式提取特征，当前实现保留了等价的 [Last Token 分支](../../src/decrl/model/model_decision.py#L123)。

```python
return hidden[rows, lengths - 1, :]
```

而且 Backbone 在 SFT 训练中被冻结。

整体结构可以简化为：

```text
State 文本 ────→ Frozen Backbone ──→ 最后一个 Token 特征 ─┐
                                                         │
Question 文本 ─→ Frozen Backbone ──→ 最后一个 Token 特征 ─┼→ Fusion → Score
                                                         │
Option 文本 ───→ Frozen Backbone ──→ 最后一个 Token 特征 ─┘
```

虽然最后一个 Token 可以通过注意力机制获取前面的信息，但没有保证它会准确编码以下内容。

- 上下左右哪些方向有墙。
- 出口相对于当前位置的方向。
- 哪些分支已经探索过。
- 当前应该探索还是回退。

在[观测压缩实验](20261213_maze_observation_truncation.md)的 512 局评测中，Raw 和 Compact 的通关率分别为 26.76% 和 21.68%。按起点配对后，得到 1556 对起点相同、相邻可通行方向不同的迷宫。两份模型各自在这些配对中的首步贪心动作变化次数均为 0。这一现象提示模型可能过度依赖坐标和方向偏好。冻结 Backbone 和最后一个 Token 池化是否导致这一现象，仍需通过消融实验验证。

这个问题可以从三个方面解决：

1. **特征提取**：如何从 Backbone 中提取更完整的状态信息。
2. **特征交互**：如何让模型根据不同的候选动作，关注地图中的不同位置。
3. **参数训练**：如何让 Backbone 本身具备理解迷宫状态的能力。

我检查了你目前的 `DecisionModel`，有以下 6 种改进方案。

---

## 一、方案总览

| 方案 | 核心思想 | 修改难度 | 额外计算量 | 推荐程度 |
|---|---|---|---|---|
| 方案一：Mean Pooling | 对所有有效 Token 求平均 | 低 | 极低 | ⭐⭐⭐ |
| 方案二：Attention Pooling | 学习哪些 Token 更重要 | 低 | 低 | ⭐⭐⭐⭐ |
| 方案三：Cross Attention | 不同动作关注不同状态信息 | 中 | 低 | ⭐⭐⭐⭐⭐ |
| 方案四：联合编码 | 将状态、问题、候选动作一起输入 Backbone | 中 | 高 | ⭐⭐⭐⭐ |
| 方案五：LoRA 微调 | 让 Backbone 学习理解迷宫 | 中 | 中 | ⭐⭐⭐⭐⭐ |
| 方案六：结构化地图编码 | 使用专门的网络编码空间信息 | 中 | 低 | ⭐⭐⭐⭐ |

这些方案可以组合使用。其中，我最推荐 **方案三 Cross Attention + 方案五 LoRA**，但应该分开实验，逐步验证。

---

## 二、方案一：Mean Pooling（平均池化）

### 2.1 当前存在的问题

假设输入有 512 个 Token，Hidden Size 为 768。

Backbone 输出为：

$$
H\in\mathbb{R}^{512\times768}
$$

当前代码只取最后一个有效 Token：

$$
h_{\text{state}}=H_{L-1}
$$

```text
Token 1     → Hidden 1     ──┐
Token 2     → Hidden 2       │
Token 3     → Hidden 3       │ 未直接使用
...                          │
Token 511   → Hidden 511   ──┘
Token 512   → Hidden 512   ───→ Decision Head
```

最后一个 Token 虽然可以通过因果注意力获取前文信息，但它原本接受的是语言模型训练，没有专门接受过将整个迷宫状态压缩成一个向量的训练。

### 2.2 修改方法

对所有有效 Token 的隐藏状态求平均。

$$
h_{\text{state}}=
\frac{\sum_{i=1}^{L}m_iH_i}
{\sum_{i=1}^{L}m_i}
$$

其中 $m_i$ 是 Attention Mask，用来排除 Padding。

修改 [model_decision.py](../../src/decrl/model/model_decision.py#L123) 中的 `_encode()`：

```python
@torch.no_grad()
def _encode(self, input_ids, attention_mask=None):
    hidden, _, _ = self.backbone(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    if attention_mask is None:
        return hidden.mean(dim=1)

    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)

    return (
        (hidden * mask).sum(dim=1)
        / mask.sum(dim=1).clamp(min=1)
    )
```

### 2.3 优缺点

优点：

- 不增加任何可训练参数。
- 修改非常简单。
- 所有有效 Token 都直接参与特征提取。

缺点：

- 所有 Token 权重相同。
- 地图中的关键符号可能被大量无关文本稀释。
- MiniMind 是因果语言模型，靠前的 Token 无法获取后面的上下文。

**建议将它作为最低成本的对照实验。** 第一轮仅修改 State 的池化方式，Question 和 Option 保持原样，方便定位收益。

> 当前三个分支共用 `_encode()`。仅对 State 做实验时，应将上面的实现单独命名为 `_encode_state()`，只在编码 `state_ids` 时调用。

---

## 三、方案二：Attention Pooling（注意力池化）

这是我认为最适合作为第一阶段正式改进的方案。

### 3.1 核心思想

Mean Pooling 默认每个 Token 同等重要，但显然迷宫状态中不同信息的重要性不同。

例如：

```text
Agent coordinate: (1,3)
Goal: (7,7)
Remaining: 12

Local map:
XXXXX
##.#.
..A#.
.#.#.
.#...

Recent physical events: ...
```

我们希望模型能够自行学习哪些 Token 更值得关注。

```text
Token 1   → Hidden 1   → 权重 0.01 ─┐
Token 2   → Hidden 2   → 权重 0.02  │
地图 Token → Hidden 3   → 权重 0.35  │
地图 Token → Hidden 4   → 权重 0.28  ├→ 加权求和 → State
出口 Token → Hidden 5   → 权重 0.20  │
...                                 │
历史 Token → Hidden N   → 权重 0.01 ─┘
```

以上权重仅作示意，由训练自动学习。

### 3.2 数学原理

对于每一个 Token 的隐藏状态 $h_i$，计算其重要程度：

$$
e_i=W_2\tanh(W_1h_i+b_1)+b_2
$$

进行 Softmax：

$$
\alpha_i=\frac{\exp(e_i)}{\sum_j\exp(e_j)}
$$

最后得到状态表示：

$$
h_{\text{state}}=\sum_i\alpha_i h_i
$$

### 3.3 代码实现

增加一个可训练的池化模块：

```python
class AttentionPooling(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, hidden, attention_mask=None):
        # hidden: [B, L, H]
        scores = self.attention(hidden).squeeze(-1)

        if attention_mask is not None:
            scores = scores.masked_fill(
                ~attention_mask.bool(),
                float("-inf"),
            )

        weights = torch.softmax(scores, dim=-1)

        return torch.sum(
            hidden * weights.unsqueeze(-1),
            dim=1,
        )
```

在 `DecisionModel.__init__()` 中增加：

```python
self.state_pool = AttentionPooling(
    self.config.hidden_size
)
```

然后修改状态特征提取：

```python
def _encode_state(self, input_ids, attention_mask):
    with torch.no_grad():
        hidden, _, _ = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    return self.state_pool(hidden, attention_mask)
```

**这里有一个非常重要的细节。**

原来的 `_encode()` 使用了：

```python
@torch.no_grad()
```

如果直接把 Attention Pooling 写进这个装饰器覆盖的函数中，新增的池化层也无法学习。

应该只冻结 Backbone 的前向计算，让池化层正常参与反向传播。

### 3.4 优缺点

优点：

- Backbone 可以继续冻结。
- 仅新增约 9.86 万个参数。
- 可以观察模型关注了哪些 Token。
- State 的输出维度仍然是 768，后面的 Fusion 和 Head 无需改变。

缺点：

所有候选动作仍然共享同一个 State 表示。

这就引出了方案三。

---

## 四、方案三：Cross Attention（交叉注意力）⭐ 最推荐

我认为这是当前 `DecisionModel` 最值得尝试的结构改进。

### 4.1 当前结构的问题

你现在的模型结构实际上是：

```text
                 State
                   │
             Frozen Backbone
                   │
              [768] 向量
                   │
Question ───────→ Fusion
                   │
              Context
                   │
        ┌──────────┼──────────┬──────────┐
        ↓          ↓          ↓          ↓
      North      South       West       East
        │          │          │          │
       MLP        MLP        MLP        MLP
        │          │          │          │
      Score      Score      Score      Score
```

对应 [model_decision.py](../../src/decrl/model/model_decision.py#L233)：

```python
fused_hidden_expand = fused_hidden.unsqueeze(1).expand(
    -1, num_options, -1
)

pairwise_hidden = torch.cat(
    [fused_hidden_expand, option_hidden],
    dim=-1,
)
```

每个候选动作拿到完全相同的环境向量。

虽然 MLP 可以学习状态和动作之间的交互，但所有地图信息已经提前压缩到了一个向量中。

实际上，不同动作需要关注的信息不同。

```text
        北
        ↑
    #   .   #
西  .   A   #  东
    #   .   #
        ↓
        南
```

- 判断 North 时，应该重点关注上方。
- 判断 South 时，应该重点关注下方。
- 判断 East 时，应该重点关注右侧的墙。
- 判断 West 时，应该重点关注左侧及其后续路径。

Cross Attention 可以提供这种能力。

### 4.2 改进后的模型结构

```text
State Text
    │
Frozen Backbone
    │
全部 Token Hidden States [L, 768]
    │
    ├──────────── Key, Value ────────────┐
    │                                    │
    │     Question + North → Query → Cross Attention → North Context
    │     Question + South → Query → Cross Attention → South Context
    │     Question + West  → Query → Cross Attention → West Context
    │     Question + East  → Query → Cross Attention → East Context
    │
    └───────────────────────────────────────────────────────

North Context + North → Choice Head → North Score
South Context + South → Choice Head → South Score
West Context  + West  → Choice Head → West Score
East Context  + East  → Choice Head → East Score
```

每个候选动作都可以从完整的状态 Token 中提取适合自己的信息。

### 4.3 数学原理

设：

- $H_s$ 为状态的全部 Token 特征。
- $h_q$ 为问题特征。
- $h_{a_i}$ 为第 $i$ 个候选动作特征。

构造 Query、Key 和 Value：

$$
Q_i=W_Q[h_q;h_{a_i}]
$$

$$
K=H_sW_K
$$

$$
V=H_sW_V
$$

候选动作对应的状态特征为：

$$
c_i=\operatorname{softmax}
\left(\frac{Q_iK^\top}{\sqrt{d_k}}\right)V
$$

最终动作分数为：

$$
s_i=\operatorname{MLP}([c_i;h_{a_i}])
$$

这样，不同动作便可以获得不同的环境表示。

### 4.4 代码实现

可以使用 PyTorch 自带的 `nn.MultiheadAttention`。

```python
self.query_proj = nn.Linear(
    hidden_size * 2,
    hidden_size,
)

self.cross_attention = nn.MultiheadAttention(
    embed_dim=hidden_size,
    num_heads=8,
    batch_first=True,
)

self.cross_norm = nn.LayerNorm(hidden_size)
```

核心前向过程：

```python
# state_tokens:   [B, L, H]
# question_hidden:[B, H]
# option_hidden:  [B, K, H]

num_options = option_hidden.size(1)

question_expand = question_hidden.unsqueeze(1).expand(
    -1, num_options, -1
)

query = self.query_proj(
    torch.cat(
        [question_expand, option_hidden],
        dim=-1,
    )
)

attended_state, _ = self.cross_attention(
    query=query,
    key=state_tokens,
    value=state_tokens,
    key_padding_mask=~state_attention_mask.bool(),
    need_weights=False,
)

context = self.cross_norm(
    query + attended_state
)

pairwise_hidden = torch.cat(
    [context, option_hidden],
    dim=-1,
)

choice_logits = self.choice_head(
    pairwise_hidden
).squeeze(-1)
```

这里展示的是核心逻辑。接入当前项目时，还需要通过 `question_to_state` 对齐问题和状态，并保留现有候选掩码。

### 4.5 为什么特别适合你的任务？

你的模型还有一个 Score 任务：

```text
What is the risk level of trying to move north?
```

Cross Attention 可以同时用于 Choice 和 Score，让不同方向的风险问题分别读取地图。

而且现有代码已经提供了来自局部地图的风险监督，可以直接利用。

**整个过程不需要在推理阶段过滤墙壁，也不需要访问隐藏的完整地图。** 所有候选动作依然参与模型打分，符合你之前要求保持 NanoJev 推理方式一致的原则。

---

## 五、方案四：State、Question、Option 联合编码

### 5.1 核心思想

当前模型分别执行：

```python
state_hidden = backbone(state)
question_hidden = backbone(question)
option_hidden = backbone(option)
```

三者直到 Backbone 编码结束之后才发生交互。

可以尝试将三者拼接成一个序列。

```text
[State]
Local map:
XXXXX
##.#.
..A#.
.#.#.
.#...

[Question]
Choose the next action ...

[Option]
Attempt one cell south to [2,3].

[Decision]
```

每个候选动作构造一条这样的输入序列。

```text
State + Question + North → Backbone → Head → Score
State + Question + South → Backbone → Head → Score
State + Question + East  → Backbone → Head → Score
State + Question + West  → Backbone → Head → Score
```

此时最后一个 Token 已经有机会同时关注地图、问题和候选动作。

### 5.2 优缺点

优点：

- 充分利用 MiniMind 原生的 Self Attention。
- 模型结构简单。
- 状态和动作可以在 Backbone 的每一层发生交互。

缺点：

- 同一个状态需要重复编码。
- 训练和推理开销明显增加。
- 必须重新设计 Token 长度预算。
- 当前结构中 State 的共享计算优势会减弱。

如果将来采用这种方案，之前实现的 Compact 格式反而有很大的价值，因为需要为 Question 和 Option 预留 Token 空间。

---

## 六、方案五：LoRA 微调 Backbone

前面几种方案主要解决如何利用 Backbone 已经提取的特征。

还有一种可能性是，Backbone 本身就没有学会理解这种字符地图。

例如：

```text
##.#.
..A#.
.#.#.
```

对于一个普通语言模型来说，这些可能只是一些标点符号组成的序列。

它未必理解二维空间中的相邻关系。

### 6.1 当前训练结构

原始训练脚本使用下列两行代码。当前版本在 [DecisionModel 初始化](../../src/decrl/model/model_decision.py#L61) 时冻结原始参数，并在[加载主干权重后](../../src/decrl/trainer/train_decision_sft.py#L29)按需插入适配器。

```python
model.backbone.requires_grad_(False)
model.backbone.eval()
```

同时 `_encode()` 中使用了：

```python
@torch.no_grad()
```

因此目前所有 SFT 的梯度都无法更新 Backbone。

### 6.2 使用 LoRA

LoRA 保留原始权重 $W_0$，训练两个低秩矩阵：

$$
W=W_0+\frac{\alpha_{\text{LoRA}}}{r}BA
$$

结构如下：

```text
                 Input
                   │
          ┌────────┴────────┐
          ↓                 ↓
    Frozen Weight       Trainable A
          │                 │
          │             Trainable B
          │                 │
          └────────┬────────┘
                   ↓
                 Output
```

建议第一轮尝试以下参数。

| 参数 | 建议初始值 |
|---|---|
| LoRA Rank | 8 |
| LoRA Alpha | 16 |
| LoRA Dropout | 0.05 |
| Target Modules | Attention 的 Q、V 投影 |
| LoRA 学习率 | 5e-5 |
| Decision Head 学习率 | 3e-4 |
| Epoch | 8 |
| Batch Size | 32 |

这些是实验起点，尚未在你的数据上验证。

需要同步修改 `_encode()` 的梯度控制。仅将 LoRA 参数设置为 `requires_grad=True`，同时保留外层 `@torch.no_grad()`，LoRA 仍然无法训练。

### 6.3 为什么不直接全参数微调？

你现在只有 653 条迷宫训练样本，而且 Choice 标签还存在噪声。

直接全参数微调存在较大的过拟合风险。

LoRA 可以先以较小的参数量验证 Backbone 的领域适配是否有价值。

---

## 七、方案六：结构化地图编码

这是针对迷宫任务的一种专门设计。

将已经公开的 5×5 局部地图转换为数值矩阵。

```text
XXXXX
##.#.
..A#.
.#.#.
.#...
```

例如：

```text
0 = 可通行
1 = 墙壁
2 = Agent
3 = 地图外
```

得到：

```text
3 3 3 3 3
1 1 0 1 0
0 0 2 1 0
0 1 0 1 0
0 1 0 0 0
```

通过 Embedding 和 CNN 编码：

```text
5×5 Local Map
      │
  Embedding
      │
    Conv2D
      │
    Conv2D
      │
    Flatten
      │
    Linear
      │
  Map Feature
```

再与语言模型特征融合。

```text
State Text ─────→ MiniMind ─────→ Text Feature ─┐
                                               │
5×5 Local Map ──→ CNN ──────────→ Map Feature ──┤
                                               ├→ Fusion → Choice
Goal Delta ─────→ MLP ──────────→ Goal Feature ─┤
                                               │
Option Text ────→ MiniMind ─────→ Action Feature┘
```

这个方案可以直接保留地图的二维空间结构。

不过，它引入了迷宫专用的网络结构，会影响 `DecisionModel` 的通用性。如果作业对模型结构有限制，还需要核对具体要求。因此我暂时不把它作为首选。

---

## 八、我建议你最终采用的模型结构

综合当前项目的通用性、训练数据规模和计算成本，我建议采用下面的结构。

```text
                       State Text
                           │
                 MiniMind + Optional LoRA
                           │
                  All Token Hidden States
                           │
             ┌─────────────┴──────────────┐
             │                            │
      Attention Pooling             Key / Value
             │                            │
      Global State                  Cross Attention
             │                            ↑
             │                          Query
             │                            │
             │                Question + Option
             │                            │
             ├────────────────────────────┤
             │                            │
             ↓                            ↓
        Noul Head                 Action-aware State
                                          │
                                 ┌────────┴────────┐
                                 ↓                 ↓
                            Choice Head        Score Head
```

三个任务分别使用适合自己的特征。

| 任务 | 特征提取方式 | 原因 |
|---|---|---|
| Noul | Attention Pooling + Question | 判断整体状态是否能够成功 |
| Choice | Cross Attention | 针对不同候选动作读取状态 |
| Score | Cross Attention | 针对具体方向判断风险 |

保留你目前的三个任务、损失函数和候选动作机制。

---

## 九、建议怎么做实验？

暂时不要把所有改动一次性加入，否则即使性能提高，也很难判断是哪个模块起到了作用。

你有 8 张 GPU，可以安排下面 8 组消融实验。

| GPU | 实验组 | State 特征提取 | Backbone |
|---|---|---|---|
| GPU 0 | A：Baseline | Last Token | Frozen |
| GPU 1 | B | Mean Pooling | Frozen |
| GPU 2 | C | Attention Pooling | Frozen |
| GPU 3 | D | Cross Attention | Frozen |
| GPU 4 | E | Last Token | LoRA |
| GPU 5 | F | Mean Pooling | LoRA |
| GPU 6 | G | Attention Pooling | LoRA |
| GPU 7 | H | Cross Attention | LoRA |

统一实验条件：

- 使用 Compact 格式，避免截断干扰实验。
- 使用原始教师标签，固定 `choice_mix_alpha=0`，与已有 Compact 基线对齐。
- 相同初始化权重。
- 相同训练数据。
- 相同训练随机种子。
- 相同训练轮数。
- 相同 512 局评测地图。
- 不过滤任何墙壁候选。

对表现最好的几组再使用多个训练随机种子复验，并单独研究标签清洗的影响。

除此之外，我建议新增三个诊断指标。

| 指标 | 衡量的能力 |
|---|---|
| 地图敏感度 | 固定当前位置和候选，改变地图后，动作概率是否变化 |
| 墙壁辨识能力 | 固定其他输入，将某方向从通路变成墙壁后，该方向概率是否下降 |
| 出口敏感度 | 固定地图和位置，改变出口坐标后，动作分布是否合理变化 |

这些指标能够帮助我们判断模型是否真正利用了环境信息。动作发生变化本身也不代表变化正确，因此需要同时观察变化方向及通关率。

---

## 十、我的最终建议

如果只允许选择一种改进方案，**我会优先选择方案三 Cross Attention，暂时保持 Backbone 冻结。**

主要有四个原因：

1. 直接缓解最后一个 Token 的信息瓶颈。
2. 允许不同候选动作关注不同地图信息。
3. 保留现有 DecisionModel 的通用性和多任务结构。
4. 可以继续复用已有的 Score 风险监督，无需额外引入推理规则。

如果 Cross Attention 仍然无法提升地图辨识能力，再引入 LoRA，验证 Backbone 表征是否构成主要瓶颈。

目前这些属于结构改进方案，实际收益还需要通过消融实验验证。

---

## 十一、选定方案与实现

本轮实现了方案二、三、四、五。第九节是实验前的建议，实际按本轮选定的方案，将 Mean Pooling 的两个位置换成联合编码，仍按四种编码方式与两种参数训练方式做完整交叉对照。保留原来的 Last Token + Frozen 作为默认配置。

| 方案 | 训练开关 | 实际实现 |
|---|---|---|
| 基线 | `--encoder last` | State、Question 和 Option 各取最后一个有效 Token，再融合评分。 |
| 二 | `--encoder attention` | 仅对 State 的有效 Token 做可训练的注意力池化。Question 和 Option 保留最后一个有效 Token。 |
| 三 | `--encoder cross` | Choice 和 Score 将问题与每个候选组成查询，使用 8 头交叉注意力读取状态 Token，通过残差和 LayerNorm 后与候选向量拼接打分。Noul 使用注意力池化。 |
| 四 | `--encoder joint` | 因果编码 `State → EOS → Question → EOS → Option`。用状态末位与问题末位融合得到上下文，再拼接已读到全文的候选末位向量打分。Noul 到问题末位结束。 |
| 五 | `--lora-rank 8` | 在任一编码方式上，对 MiniMind 的 8 层 Q、V 投影加入 LoRA。原始参数始终冻结。适配器的缩放参数为 16，Dropout 为 0.05，学习率为 5e-5。 |

[模型实现](../../src/decrl/model/model_decision.py)将冻结范围限定在原始参数上，梯度能传到池化、交叉注意力和 LoRA 层。联合编码一次计算状态前缀的 Key/Value 缓存，各候选独立读取同一份缓存，彼此看不到对方。512 是每段文本的上限，联合编码保留与其余组相同的状态内容，再接问题和候选，拼接后可超过 512，但受 MiniMind 位置上限约束。

[训练脚本](../../src/decrl/trainer/train_decision_sft.py)对新增配置保存编码方式、LoRA 参数、观测格式和长度上限。[离线评测](../../src/decrl/evaluator/eval_decision_sft.py)和 [Demo](../../src/decrl/demo/maze.py) 自动读取这些设置。原始基线沿用旧版纯权重格式，评测本轮基线时需显式指定 `--observation-format compact`。

## 十二、解决前后的效果对比

### 12.1 实验设置

- 训练集 653 条，开发集 215 条，测试集 211 条。所有组从同一份 `full_sft_768.pth` 初始化，使用 Compact 输入，固定 `--choice-mix-alpha 0`。LoRA 的缩放参数与标签混合系数相互独立。
- 使用训练种子 42、43、44。每次训练使用一张 A800，8 轮，批量 32，决策网络学习率 3e-4，按开发集 Choice CE 最低的轮次选权重。Choice、Noul、Score 损失权重分别为 1、0.25、0.25。
- 每份权重在同一批 512 张 8×8 迷宫上贪心评测，难度 `normal`，地图种子 0–511，每局 32 步。所有未尝试方向都参与排序，保留撞墙候选。没有候选时由环境按原规则回退。
- 种子 42 的基线重训权重与上一轮 Compact 权重的 SHA-256 一致。两次评测的 512 条动作轨迹、离线指标和在线指标均一致。
- 各训练种子内，按地图和坐标取八组都实际选过分支的最短路径岔路口。至少两条未尝试方向可通行时，忽略原地碰撞，第一次走入的方向若缩短到出口的最短距离则记为正确。完整地图仅用于事后分析，实际决策只使用公开观测。
- 可避免碰撞率的分母为至少有一个可通行候选的决策次数。每百步碰撞数计入全部碰撞，步数含强制回退。Choice Top-1 在多个教师最高分并列时接受任一并列动作。

### 12.2 三个训练种子的平均效果

**交叉注意力加 LoRA 的平均通关率最高，为 25.26%，比 Compact 基线高 1.95 个百分点。** 单项改动中，注意力池化的通关率最高，为 24.61%。联合编码加 LoRA 的离线表现和避障指标最好，但平均通关率为 22.92%。

每列先在各训练种子内计算，再取三个种子的算术平均。种子 42、43、44 分别有 1057、1090、1045 个八组共同岔路。这个交集比前一轮两组对照的交集更小，两轮的岔路选对率不能直接相减。

| 实验组 | Choice CE ↓ | Choice Top-1 ↑ | 可避免碰撞率 ↓ | 共同岔路选对率 ↑ | 通关率 ↑ | 每百步碰撞数 ↓ | 成功回合平均步数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 基线 Last Token | 0.8624 | 64.61% | 48.30% | 63.73% | 23.31% | 51.39 | 26.29 |
| 二 · 注意力池化 | 0.8646 | 62.24% | 47.82% | 62.83% | 24.61% | 51.03 | 26.32 |
| 三 · 交叉注意力 | 0.8716 | 64.61% | 47.60% | 60.98% | 22.66% | 51.22 | 26.48 |
| 四 · 联合编码 | 0.8575 | 67.93% | 45.52% | 56.67% | 22.46% | 50.56 | 25.88 |
| 五 · Last Token + LoRA | 0.8603 | 64.93% | 48.07% | 63.40% | 23.37% | 51.28 | 26.46 |
| 二 + 五 | 0.8645 | 64.45% | 48.05% | 63.78% | 24.28% | 51.20 | 26.16 |
| 三 + 五 | 0.8691 | 63.19% | 47.69% | 62.38% | 25.26% | 51.25 | 26.21 |
| 四 + 五 | 0.8521 | 70.14% | 45.17% | 57.00% | 22.92% | 50.40 | 25.96 |

### 12.3 逐种子通关结果

每个单元格给出 512 局中的通关局数与通关率。三次训练重复使用相同地图，合计完成 12,288 局评测，独立地图数为 512。变化量用未四舍五入的比例计算。

| 实验组 | 训练种子 42 | 训练种子 43 | 训练种子 44 | 平均通关率 ± 样本标准差 | 较基线变化（百分点） |
|---|---:|---:|---:|---:|---:|
| 基线 Last Token | 111 局（21.68%） | 120 局（23.44%） | 127 局（24.80%） | 23.31% ± 1.57% | +0.00 |
| 二 · 注意力池化 | 123 局（24.02%） | 132 局（25.78%） | 123 局（24.02%） | 24.61% ± 1.01% | +1.30 |
| 三 · 交叉注意力 | 116 局（22.66%） | 119 局（23.24%） | 113 局（22.07%） | 22.66% ± 0.59% | -0.65 |
| 四 · 联合编码 | 118 局（23.05%） | 123 局（24.02%） | 104 局（20.31%） | 22.46% ± 1.92% | -0.85 |
| 五 · Last Token + LoRA | 111 局（21.68%） | 120 局（23.44%） | 128 局（25.00%） | 23.37% ± 1.66% | +0.07 |
| 二 + 五 | 130 局（25.39%） | 122 局（23.83%） | 121 局（23.63%） | 24.28% ± 0.96% | +0.98 |
| 三 + 五 | 141 局（27.54%） | 127 局（24.80%） | 120 局（23.44%） | 25.26% ± 2.09% | +1.95 |
| 四 + 五 | 117 局（22.85%） | 128 局（25.00%） | 107 局（20.90%） | 22.92% ± 2.05% | -0.39 |

**最高均值对训练种子敏感。** 方案三加五相对基线分别多通关 30 局、多 7 局、少 7 局。种子 42 新通关 50 张地图，同时丢失 20 张基线能通过的地图。只看另外两个种子，两组均合计通关 247 局。三次训练不足以确认稳定提升。

**单独启用 LoRA 收益很小。** 方案五相对基线三次合计仅多通关 1 局。方案二只训练新增池化层和原有决策层，平均提升 1.30 个百分点，三个种子的样本标准差为 1.01 个百分点。如果需要保留冻结主干，这组值得优先考虑。

**本次只比较 Compact 下的编码方式。** 之前 Raw 的 26.76% 来自训练种子 42。相同种子下，方案三加五达到 27.54%，比 Raw 多通关 4 局。本轮没有对 Raw 做三种子复验，不能据此判断两者谁更稳定。

### 12.4 模型是否更依赖地图

[回放评测](../../src/decrl/evaluator/eval_maze_policy.py)在正常对局结束后额外做以下诊断。这些改动不会进入训练或影响实际回放。表中次数为三个训练种子的平均值。

1. **首步方向变化。** 比较起点相同、相邻通路集合不同的 1556 对真实地图，统计贪心首步不同的配对数。这些地图的出口也可能不同，因此该指标不能单独证明模型识别了墙。
2. **单格添墙。** 对 512 个初始观测中的 1003 个可通行相邻方向，逐个将该格从 `.` 改成 `#`，其他信息和所有候选保持不变。统计该方向概率下降的比例，以及原概率减去改后概率的平均值。负值表示概率平均上升。
3. **只改出口。** 事后用完整地图选取视野外、距原出口曼哈顿距离最远的另一通路格作为新出口，重算相对坐标。比较首步动作分布的总变差距离 $\mathrm{TV}(p,q)=\tfrac12\sum_a|p(a)-q(a)|$。距离只衡量响应强度。

| 实验组 | 首步改变对数 / 1556 | 首步碰撞次数 / 512 | 添墙后概率下降比例 | 目标方向概率平均降幅（百分点） | 改出口后平均 TV |
|---|---:|---:|---:|---:|---:|
| 基线 Last Token | 8.0 | 315.0 | 49.72% | -0.0001 | 0.0015 |
| 二 · 注意力池化 | 40.0 | 317.3 | 51.45% | -0.0031 | 0.0081 |
| 三 · 交叉注意力 | 72.3 | 301.0 | 50.61% | -0.0123 | 0.0029 |
| 四 · 联合编码 | 331.3 | 240.0 | 65.60% | +0.3404 | 0.0573 |
| 五 · Last Token + LoRA | 14.7 | 309.7 | 50.35% | +0.0060 | 0.0013 |
| 二 + 五 | 17.3 | 310.3 | 48.79% | -0.0052 | 0.0097 |
| 三 + 五 | 124.3 | 295.3 | 52.04% | +0.0379 | 0.0337 |
| 四 + 五 | 406.3 | 241.3 | 67.93% | +0.4371 | 0.0628 |

联合编码加 LoRA 在 67.93% 的单格添墙测试中降低了对应方向的概率，平均降幅仅 0.4371 个百分点。相对基线，它每 512 局平均少了约 74 次首步碰撞，可避免碰撞率从 48.30% 降至 45.17%。但共同岔路选对率也从 63.73% 降至 57.00%。走错分支会消耗探索和强制回退步数，能解释为何避障改善与通关收益不一致。该统计只能反映实际轨迹中的关联。

交叉注意力加 LoRA 的添墙响应方向正确率只有 52.04%。它对出口变化的平均 TV 为 0.0337，三个种子分别约为 0.0966、0.0018、0.0026。首轮对出口的强响应没有在另外两轮复现，不能将平均通关率提升直接归因于学会了读图。现有监督、输入格式和训练轮数下，最后一个 Token 的特征提取仍只是可能的瓶颈之一。

### 12.5 复现与产物

训练和评测均从项目根目录运行。以下示例复现交叉注意力加 LoRA，输出到独立目录。

```bash
.venv/bin/python -m decrl.trainer.train_decision_sft \
    --encoder cross --lora-rank 8 --lora-alpha 16 --lora-dropout 0.05 --lora-lr 5e-5 \
    --observation-format compact --choice-mix-alpha 0 --max-length 512 \
    --seed 42 --epochs 8 --batch-size 32 --lr 3e-4 --device cuda:0 \
    --output-dir checkpoints/reproduce_cross_lora

.venv/bin/python -m decrl.evaluator.eval_maze_policy \
    --checkpoint checkpoints/reproduce_cross_lora/decision_sft_768_cross_lora8.pth \
    --observation-format compact --device cuda:0 --episodes 512 \
    --output outputs/reproduce_cross_lora.json
```

冻结组省略 LoRA 参数。将 `--encoder` 改为 `last`、`attention`、`cross` 或 `joint` 即可切换编码。对同一训练种子的八个结果文件按基线在前的顺序运行下列命令，可复核共同岔路和相对基线的新增、丢失通关局数。

```bash
.venv/bin/python -m decrl.evaluator.compare_maze_policies outputs/encoder_20261214/eval-*.json
```

- [逐次指标 CSV](20261214_frozen_backbone_last_token_pooling.csv) 含训练种子、选中轮次、权重位置、各项指标及配对统计。比例以 0–1 表示，`per100` 和 `success_length` 分别为次数和步数。
- 模型权重保存在 `checkpoints/encoder_20261214/`，训练日志、评测日志和逐局动作序列保存在 `outputs/encoder_20261214/`。种子 42 位于各自根目录，43 和 44 分别位于 `seed-43/` 与 `seed-44/`。
- `eval-0` 至 `eval-7` 依次对应基线、方案二、三、四、五、二加五、三加五、四加五。文件编号表示实验组，复验时 GPU 编号按空闲情况分配。
- [编码器测试](../../tests/test_decision_encoders.py)覆盖掩码、候选重排、联合编码缓存等价性、梯度、LoRA 更新和权重重载。[回放测试](../../tests/test_maze_policy_eval.py)检查墙壁候选参与贪心选择、诊断统计和地图配对。
