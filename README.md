# DecRL

## Quick Start

### Clone Repository

```bash
git clone https://github.com/whY-note/decrl.git

cd decrl
mkdir -p third_party
git clone https://github.com/whY-note/minimind.git third_party/minimind
git -C third_party/minimind checkout --detach 99a6a7c5ad55c75a4473aa2b4a8d960e5b3366c1
```

This MiniMind revision includes the packaging configuration for the editable
dependency. Run the remaining commands from the `decrl/` directory.

### Environment

Install Python 3.11, sync the locked dependencies, and activate the environment.

```bash
uv python install 3.11
uv sync --locked --python 3.11
source .venv/bin/activate
```

### Download Dataset

Training and evaluation use `data/NanoJev-Data/unified/hard/` by default.
[Hugging Face CLI download guide](https://huggingface.co/docs/huggingface_hub/guides/cli#hf-download)

```bash
HF_HUB_CACHE="$PWD/data/.hf-cache" hf download C-Tianyu/NanoJev-Data \
  --repo-type dataset \
  --revision unified-games-v1 \
  --include 'unified/hard/*' \
  --local-dir data/NanoJev-Data
```

Place your MiniMind full-SFT checkpoint at `checkpoints/full_sft_768.pth`, or
pass its path to training with `--backbone`. If you still need to copy the
checkpoint after training MiniMind with its default output directory, it is
under `third_party/minimind/out/`.

```bash
mkdir -p checkpoints
cp third_party/minimind/out/full_sft_768.pth checkpoints/full_sft_768.pth
```

### Train

```bash
CUDA_VISIBLE_DEVICES=0 python -m decrl.trainer.train_decision_sft \
  --data-dir data/NanoJev-Data/unified/hard \
  --device cuda:0 \
  --batch-size 32 \
  --epochs 8 \
  --output outputs/decision_sft_768.pth
```

### Evaluation

```bash
CUDA_VISIBLE_DEVICES=0 python -m decrl.trainer.eval_decision_sft \
  --checkpoint outputs/decision_sft_768.pth \
  --device cuda:0 \
  --split test ood
```

---

## TODO
### SFT
- [ ] 把 `src/decrl/trainer/train_decision_sft.py` 和 `src/decrl/trainer/eval_decision_sft.py` 改成与任务无关
- [ ] 提高正确率
- [ ] 创建交互环境

### PPO
