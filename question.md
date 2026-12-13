# Question

1. DecisionModel 里面应该是noul_head,choice_head,score_head 的loss相加在一起，一起训练，还是分别训练？

   **回答**：先按题型分别计算 loss，再加权相加，用同一个优化器做一次 `backward()` 和 `step()`。这就是联合训练。按这次作业的初始设置，每种 loss 先在该题型有标签的题目上取平均，再合并。

   ```python
   loss = loss_choice + 0.25 * loss_noul + 0.25 * loss_score
   ```

   - **Choice** 用教师给的动作概率做软标签交叉熵。
   - **Noul** 用回合成败的 `0/1` 标签做 `binary_cross_entropy_with_logits`。
   - **Score** 用风险等级对应的类别索引做交叉熵。

   三项 loss 都会更新共享的 `fusion`。每项还会更新它自己的 head，MiniMind 主干保持冻结。某个批次缺少一种题型或该题型没有有效标签时，略过对应的 loss。整批没有监督信号时跳过这次更新。

   可以先分开测试各分支，再跑联合训练。即使为了方便把三类数据分别组批，也可以先跑三个前向，合并 loss 后再更新一次。现有 [`model_decision.py`](model/model_decision.py#L52) 返回各题型的 logits，训练代码负责算 loss。这与 [指南第 4 节](JEV_IMPLEMENTATION_GUIDE.md#4-完成监督训练与单局回放) 的分工一致。你的 [`model_decision_yhw.py`](model/model_decision_yhw.py#L88) 已经采用了合并 loss 的思路，其中 Choice 的硬标签交叉熵和 Score 的 MSE 需要改成这里的监督目标。

2. 怎么判断自己写的模型代码是正确的？怎么debug

   **回答**：先验证一小批数据能否正确前向和反传，再验证模型能否记住一小组样本。可以按下面的顺序排查。

   1. **查输入和标签对齐。** 先手工构造第 3 题的一个请求，再加一个候选数不同的请求。在 `prepare_decision_batch()` 返回后打印 `question_to_state`、`option_counts` 和 `metadata`。确认问题指向正确的状态，Choice 教师概率按选项 ID 对齐且行和为 1，Score 标签索引与该题的等级顺序一致。
   2. **查形状和补齐。** 在 `_encode()` 返回处和 head 打分处放断点。对右侧 padding，mask 为 `[1, 1, 0]` 时应该取索引 1 的 token 向量。`_encode()` 返回 `[N, H]`，Noul logits 是 `[Q]`，Choice 和 Score 是 `[Q, K]`。检查真实候选的 logits 有限，补齐项是 `-inf` 且 softmax 概率为 0，有效候选的概率和为 1。再试只有一个候选、只有 Noul，以及候选重排后按 ID 对齐概率的情况。
   3. **查 loss 和梯度。** 单独打印三项 loss，确认它们有限。计算 Choice 软标签交叉熵时，先对每题做 `log_softmax(dim=-1)`，再把无效位置的 log-prob 置零，避免 `0 * -inf` 产生 `NaN`。对一个三类题都有有效标签的批次做反传后，检查 `fusion` 与三个 head 的梯度存在且有限，主干参数的 `grad` 为 `None`。如果仅测某一类题，其他 head 没有梯度是正常的。
   4. **查训练是否学得到。** 固定几条标签明确的样本反复训练，观察每种 loss 是否下降，预测能否逐步接近标签。小批量能过拟合说明输入、标签和更新链路基本跑通，泛化效果再看独立验证集。

   具体 debug 时，可以在组批返回后先加 `breakpoint()`，用 `p inputs["option_ids"].shape` 和 `p metadata` 核对输入，再到打分后用 `p outputs["choice"]["logits"]` 检查每道题的输出。先用 CPU 和固定样本能让问题更容易重现。

3. 数据输入是怎么样的？是noul,choice,score三种类型同时输入？还是分开的？（与问题1相关）

   **回答**：一个请求可以包含同一状态下的三种题，也可以只包含其中一种。一个 batch 可以混合不同题型。`forward()` 根据每道题的 `kind` 把它送到对应的 head，然后训练代码把这个 batch 中有标签的各项 loss 加起来。

   | 题型 | 题目输入 | 训练标签 |
   | --- | --- | --- |
   | Choice | 「下一步往哪里走？」加动作候选，例如向左、向右 | 按动作 ID 对齐的教师概率，例如左 0.2、右 0.8 |
   | Noul | 「这局能到出口吗？」只有题目文本 | 回合成败 0 或 1 |
   | Score | 「向右走的风险等级是什么？」加风险等级候选，例如 0、1、2 | 正确等级在该题选项列表里的索引 |

   Score 的题目写明要评估的动作，候选是风险等级。如果还想评估向左走，可以再加一道 `risk/left`。下面的例子从 `decrl/` 目录运行。

   ```python
   from decrl.model.decision_batch import prepare_decision_batch
   from decrl.model.decision_schema import DecisionRequest, Option, Question
   from decrl.trainer.train_decision_sft import init_decision_model
   from decrl.utils import load_tokenizer

   request = DecisionRequest(
       state="当前位置 (2, 3)，左侧是墙，右侧可通行，出口在右边。",
       questions={
           "move": Question("choice", "下一步往哪里走？", [
               Option("left", "向左移动"),
               Option("right", "向右移动"),
           ]),
           "success": Question("noul", "这局能到出口吗？"),
           "risk/right": Question("score", "向右走的风险等级是什么？", [
               Option("closer", "安全且接近出口", 0.0),
               Option("same_or_farther", "安全但没有接近出口", 1.0),
               Option("collision", "撞墙或越界", 2.0),
           ]),
       },
   )

   tokenizer = load_tokenizer()
   model = init_decision_model("checkpoints/full_sft_768.pth")
   inputs, metadata = prepare_decision_batch([request], tokenizer)
   outputs = model(**inputs)

   assert inputs["question_to_state"].tolist() == [0, 0, 0]
   assert inputs["option_valid_mask"].sum(dim=-1).tolist() == [2, 0, 3]
   assert outputs["choice"]["mask"].sum().item() == 2
   assert outputs["noul"]["logits"].shape == (1,)
   assert outputs["score"]["logits"].shape == (1, 3)
   ```

   这里状态只编码一次，三个问题共享它的表示。组批时用 `option_valid_mask` 标出 5 个真实选项，Noul 的有效候选数为 0。训练标签单独保存，用输出中的 `question_indices` 找到对应的 `metadata`，再按问题名和选项 ID 对齐。上述示例对应当前的 `model_decision.py`。如果继续用自己的 `model_decision_yhw.py`，可以保留 `[B, K, L_o]` 的布局，但需要在外部按题型组批，或在自己的 `forward()` 里增加题型分流，并让 Noul 可以省略候选。

4. 送进模型的数据到底是什么样的？它的问题类型标签是怎么打上去？

   **回答**：题型是你构造题目时写入的字段。第 3 题的 `Question("choice", ...)` 等价于 `Question(kind="choice", text=..., options=...)`。Maze 适配层创建「下一步往哪里走」时写 `"choice"`，创建「能否到出口」时写 `"noul"`，创建「向右走的风险」时写 `"score"`。这个字段告诉模型该用哪个 head。教师动作概率、回合成败、正确风险等级是另外保存的训练标签。 [请求类型定义](model/decision_schema.py#L12) · [Maze 数据约定](JEV_IMPLEMENTATION_GUIDE.md#L53)

   接着运行第 3 题的例子。保留它的 `request`，再加一个只有一道 Choice 题的请求，新题只有一个候选。

   ```python
   another_request = DecisionRequest(
       state="第二个迷宫状态，只有向下可以走。",
       questions={
           "move": Question(
               kind="choice",
               text="下一步往哪里走？",
               options=[Option("down", "向下移动")],
           ),
       },
   )
   inputs, metadata = prepare_decision_batch([request, another_request], tokenizer)
   ```

   此时 `model(**inputs)` 收到下表这些字段。方括号里的形状中，`T_s`、`T_q`、`T_o` 是各组分词并补齐后的 token 长度。

   | 字段 | 这个例子中的值或形状 | 含义 |
   | --- | --- | --- |
   | `state_ids` | `[2, T_s]` | 两个状态，每行是一串整数 token ID |
   | `question_ids` | `[4, T_q]` | 四道题，顺序是 `move`、`success`、`risk/right`、第二个 `move` |
   | `question_kinds` | `["choice", "noul", "score", "choice"]` | 组批代码从每个 `question.kind` 取出，顺序与题目行一致 |
   | `question_to_state` | `tensor([0, 0, 0, 1])` | 前三道题用第 0 个状态，第四道题用第 1 个状态 |
   | `option_counts` | `[2, 0, 3, 1]` | 每道题有几个候选，Noul 是 0 |
   | `option_ids` | `[6, T_o]` | 六行真实候选，依次是左、右、三个风险等级、下 |
   | 三组 `attention_mask` | 与各自的 token 张量同形 | 1 是有效 token，0 是右侧 padding |

   `metadata` 由外部保留，第 0 条的 `key` 是 `(0, "move")`，候选 ID 是 `["left", "right"]`。假设教师给出的概率按 ID 写成 `{"right": 0.8, "left": 0.2}`，计算 loss 前就按候选顺序排成 `[0.2, 0.8]`。如果想看到实际 token ID，可以打印 `inputs["state_ids"][0].tolist()`。 [实际组批代码](trainer/train_decision.py#L27)

5. 一次batch在forward时是要先提前选出同一类问题组成一个batch，一起forward？还是一个batch里面还有不同类问题，在forward函数里面再按照类型分开，分别计算 loss ？

   **回答**：对当前的 `model_decision.py`，用**混合 batch**，调用一次 `model(**inputs)`。模型根据 `question_kinds` 分流，返回各题型的 logits。随后由训练代码按题型计算 loss 并加权求和。原始 batch 可以按 **状态请求** 组批，不需要提前把 Choice、Noul 和 Score 拆开。

   用第 4 题的四道题，`forward()` 分组后会得到下面的输出。它先编码两个状态，再用 `question_to_state` 让前三道题共用第 0 个状态向量。Choice 的第二题只有一个候选，第二列的 logit 会是 `-inf`。

   | 输出 | `question_indices` | logits 形状 |
   | --- | --- | --- |
   | `outputs["choice"]` | `[0, 3]` | `[2, 2]`，候选 mask 为 `[[True, True], [True, False]]` |
   | `outputs["noul"]` | `[1]` | `[1]` |
   | `outputs["score"]` | `[2]` | `[1, 3]` |

   例如，Choice 输出的第二行满足 `question_indices[1] == 3`，所以它对应 `metadata[3]` 的 `(1, "move")`，也就是原 batch 的第四道题。下面接第 4 题的 `inputs` 计算一次联合 loss，标签是这组示例的假设值。

   ```python
   import torch
   import torch.nn.functional as F

   outputs = model(**inputs)
   choice = outputs["choice"]
   teacher_probs = choice["logits"].new_tensor([[0.2, 0.8], [1.0, 0.0]])
   log_probs = choice["logits"].log_softmax(dim=-1)
   log_probs = log_probs.masked_fill(~choice["mask"], 0.0)
   loss_choice = -(teacher_probs * log_probs).sum(dim=-1).mean()

   noul_logits = outputs["noul"]["logits"]
   loss_noul = F.binary_cross_entropy_with_logits(noul_logits, noul_logits.new_tensor([1.0]))

   score_logits = outputs["score"]["logits"]
   score_targets = score_logits.new_tensor([0], dtype=torch.long)
   loss_score = F.cross_entropy(score_logits, score_targets)

   loss = loss_choice + 0.25 * loss_noul + 0.25 * loss_score
   loss.backward()
   ```

   实际训练时在反传前清梯度、反传后调用 `optimizer.step()`。如果某类题在这个 batch 里不存在，就跳过它的 loss。 [模型分组逻辑](model/model_decision.py#L74) · [损失权重约定](JEV_IMPLEMENTATION_GUIDE.md#L67)

   如果继续用你自己的 `model_decision_yhw.py`，可以先采用更容易调试的方案，由外部每次组一个同类题的小批次，分别传 `kind="choice"`、`kind="noul"` 或 `kind="score"`，最后合并 loss 再反传。你这版的 `kind` 在一次调用里是一个字符串，所以签名里应写 `*, kind,`，注释也可以改成「整批题型」。Noul 分支算出自己的 logits 后要立即返回，避免继续执行下面的 `option_ids.size()`。想让这版一次接收混合 batch 时，再把 `kind` 改成每题一个值并按行分组。 [你这版的入口](model/model_decision_yhw.py#L55)

