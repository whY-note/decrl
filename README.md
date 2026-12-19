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

### Maze Browser Demo

From the repository root, with the environment active, start the demo and open
<http://127.0.0.1:8000/>. For VS Code Remote, forward port 8000 in the Ports panel.

```bash
python -m decrl.demo.maze
```

The page shows the full 8×8 maze beside the model's 5×5 view. At least three
cells on each edge are walkable, and all walkable cells are connected. Edit the
seed and difficulty, then select **开局** to start a new maze with those settings.
Easy maps allow 20 attempts, normal maps 32, and hard maps 48. Their shortest
routes are 6–9, 12–17, and 20–26 moves, respectively. The default is normal.
Use `--difficulty hard` to start in hard mode.
Use the arrow keys or on-screen direction buttons to
play, or let the model step and run automatically. The decision panel shows the
current Choice, Noul, and Score probabilities. The history records the action
source, movement or collision, and reward for each physical attempt. At a
dead end, the environment supplies the next backtracking direction.

The default checkpoint is `checkpoints/decision_sft_768.pth` and the default
device is CPU. Use `--checkpoint PATH` for other compatible weights or
`--device cuda:0` for GPU inference. The page supports manual play when the
default checkpoint is missing. To run manual mode with only Python 3.11+,
use the source directory directly.

```bash
PYTHONPATH=src python -m decrl.demo.maze --manual-only
```

For rollouts, use `decrl.envs.maze_env.MazeEnv` directly.
`reset(seed, difficulty="hard")` returns the initial observation.
`step(action_id)` returns the next observation,
reward, termination flag and event information. When the observation has a
`forced_action`, pass that direction to `step` to advance one physical attempt.

---

## TODO
### SFT
- [x] 把 `train_decision_sft.py` 和 `eval_decision_sft.py` 改成与任务无关
- [ ] 提高正确率
- [x] 创建 Maze 交互环境

### PPO
