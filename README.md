# RL

## Quick Start

### Clone Repository
```bash
git clone ...
```

### Environment

Sync the environment with uv.

```bash
cd decision_rl
uv sync --locked
```

MiniMind is an editable dependency at `third_party/minimind/`. Training loads
`checkpoints/full_sft_768.pth` by default. Use `--backbone` to select another
checkpoint.

To activate the environment,
```bash

source .venv/bin/activate
```

### Train

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.trainer.train_decision_sft \
  --data-dir ../data/NanoJev-Data/unified/hard \
  --device cuda:0 \
  --batch-size 32 \
  --epochs 8 \
  --output out/decision_sft_768.pth
```

### Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python -m src.trainer.eval_decision_sft \
  --checkpoint out/decision_sft_768.pth \
  --device cuda:0 \
  --split test ood
```

---

## TODO
### SFT
- [ ] 把 `src/trainer/train_decision_sft.py` 和 `src/trainer/eval_decision_sft.py` 改成与任务无关
- [ ] 提高正确率

### PPO
