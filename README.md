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

Run from the `decrl/` directory. Training with `full_sft_768.pth` saves
`checkpoints/decision_sft_768.pth` by default. Use `--data-dir` to select another
dataset or `--output-dir` to save the checkpoint in another directory.

```bash
CUDA_VISIBLE_DEVICES=0 python -m decrl.trainer.train_decision_sft --device cuda:0
```

### Evaluation

Run after training saves its checkpoint. Evaluation loads
`checkpoints/decision_sft_768.pth` by default. Use `--checkpoint` if you changed
the backbone filename or output directory during training.

```bash
CUDA_VISIBLE_DEVICES=0 python -m decrl.evaluator.eval_decision_sft --device cuda:0
```

---

## TODO
### SFT
- [x] 把 `train_decision_sft.py` 和 `eval_decision_sft.py` 改成与任务无关
- [ ] 提高正确率
- [ ] 创建交互环境

### PPO
