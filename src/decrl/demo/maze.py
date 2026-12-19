import argparse
import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from decrl.envs.maze import MazeTask
from decrl.envs.maze_env import (
    DEFAULT_DIFFICULTY,
    DEFAULT_SEED,
    DIFFICULTY_STEPS,
    Difficulty,
    MazeEnv,
    MazeObservation,
    serialize_observation,
)
from decrl.model.decision_schema import DecisionRequest


DEFAULT_CHECKPOINT = Path("checkpoints/decision_sft_768.pth")
MAX_BROWSER_INTEGER = 2**53 - 1
STATIC_ROUTES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/maze.css": ("maze.css", "text/css; charset=utf-8"),
    "/maze.js": ("maze.js", "text/javascript; charset=utf-8"),
}


class MazePolicy:
    def __init__(self, checkpoint: Path, device: str, *, task: MazeTask | None = None, max_length: int | None = None):
        import torch

        from decrl.model.model_decision import DecisionModel
        from decrl.utils import load_tokenizer

        self.torch = torch
        model, saved = DecisionModel.from_checkpoint(checkpoint)
        self.task = task or MazeTask(observation_format=saved.get("observation_format") or "raw")
        self.max_length = saved.get("max_length", 512) if max_length is None else max_length
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.name = checkpoint.name
        self.tokenizer = load_tokenizer()
        self.model = model.to(self.device).eval()

    def predict(self, request: DecisionRequest) -> dict:
        with self.torch.inference_mode():
            inputs, metadata = self.task.prepare_batch([request], self.tokenizer, max_length=self.max_length)
            outputs = self.model(**{
                key: value.to(self.device) if self.torch.is_tensor(value) else value
                for key, value in inputs.items()
            })
            decision = {"choice": {}, "noul": None, "score": {}}
            if self.task.observation_format == "compact":
                decision["state_text"] = self.tokenizer.decode(inputs["state_ids"][0], skip_special_tokens=True)
            for kind, head in outputs.items():
                for row, question_index in enumerate(head["question_indices"]):
                    info = metadata[question_index]
                    logits = head["logits"][row]
                    if kind != "noul":
                        logits = logits[head["mask"][row]]
                    if not self.torch.isfinite(logits).all().item():
                        raise ValueError("The model returned non-finite logits.")
                    if kind == "noul":
                        decision["noul"] = logits.sigmoid().item()
                        continue
                    probabilities = logits.softmax(dim=-1).tolist()
                    by_id = dict(zip(info["option_ids"], probabilities, strict=True))
                    if kind == "choice":
                        decision["choice"] = by_id
                    else:
                        action_id = info["key"][1].removeprefix("risk/")
                        decision["score"][action_id] = by_id
        return decision


class StaleRevision(ValueError):
    """The browser tried to act on an older observation."""


def _seed(value: object) -> int:
    if type(value) is not int or abs(value) > MAX_BROWSER_INTEGER:
        raise ValueError("请输入安全整数范围内的地图种子（±9007199254740991）。")
    return value


class MazeDemo:
    """Own the single local demo, including the policy outputs for the current step."""

    def __init__(
        self, seed: int, policy: MazePolicy | None, model_note: str | None, *,
        difficulty: Difficulty = DEFAULT_DIFFICULTY,
    ):
        self.env = MazeEnv()
        self.task = policy.task if policy else MazeTask()
        self.policy = policy
        self.model_note = model_note
        self.lock = Lock()
        self.revision = -1
        self.reset(seed, difficulty)

    def _update(self, observation: MazeObservation) -> None:
        self.revision += 1
        self.observation = observation
        self.state_text = serialize_observation(observation)
        self.decision = None
        self.suggestion = None
        self.prediction_error = None
        if self.policy is None or not observation.candidates:
            return
        request = self.task.build_request(self.state_text, observation.candidates)
        try:
            self.decision = self.policy.predict(request)
        except (RuntimeError, ValueError) as exc:
            self.prediction_error = f"当前步推理失败，可以继续手动操作。{exc}"
        else:
            self.state_text = self.decision.pop("state_text", self.state_text)
            self.suggestion = max(self.decision["choice"], key=self.decision["choice"].__getitem__)

    def reset(self, seed: object, difficulty: Difficulty = DEFAULT_DIFFICULTY) -> None:
        self._update(self.env.reset(_seed(seed), difficulty=difficulty))

    def step(self, revision: object, mode: object, action: object = None) -> None:
        if type(revision) is not int:
            raise ValueError("步进请求缺少当前回合版本。")
        if revision != self.revision:
            raise StaleRevision("回合已更新，请按当前状态操作。")
        if self.observation.outcome != "in_progress":
            raise ValueError("本局已结束，请先开局。")
        if mode not in ("manual", "model", "forced"):
            raise ValueError("未知的步进方式。")
        forced = self.observation.forced_action
        if forced:
            if mode != "forced":
                raise ValueError("当前需要先沿已走通路线回退。")
            chosen = forced
        elif mode == "manual":
            if not isinstance(action, str) or action not in {option.id for option in self.observation.candidates}:
                raise ValueError("请选择当前可用的方向。")
            chosen = action
        elif mode == "model" and self.suggestion is not None:
            chosen = self.suggestion
        else:
            raise ValueError("当前没有可执行的模型动作。")
        observation, _, _, _ = self.env.step(chosen, actor="manual" if mode == "manual" else "model")
        self._update(observation)

    def snapshot(self) -> dict:
        observation = self.observation
        return {
            "revision": self.revision,
            "seed": self.env.seed,
            "difficulty": self.env.difficulty,
            "board": self.env.grid,
            "start": self.env.start,
            "goal": observation.goal,
            "position": observation.position,
            "local_map": observation.local_map,
            "max_steps": observation.max_steps,
            "used_steps": observation.used_steps,
            "remaining_steps": observation.remaining_steps,
            "collisions": self.env.collisions,
            "total_reward": self.env.total_reward,
            "outcome": observation.outcome,
            "direction_memory": observation.direction_memory,
            "candidates": [asdict(option) for option in observation.candidates],
            "forced_action": observation.forced_action,
            "model_name": self.policy.name if self.policy else None,
            "model_note": self.prediction_error or self.model_note,
            "decision": self.decision,
            "suggestion": self.suggestion,
            "state_text": self.state_text,
            "history": [asdict(event) for event in self.env.events],
        }


class MazeServer(ThreadingHTTPServer):
    def __init__(self, port: int, demo: MazeDemo):
        self.demo = demo
        super().__init__(("127.0.0.1", port), MazeHandler)


class MazeHandler(BaseHTTPRequestHandler):
    server: MazeServer

    def _respond(self, content: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def _json(self, data: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._respond(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/api/state":
            with self.server.demo.lock:
                state = self.server.demo.snapshot()
            self._json(state)
        elif path in STATIC_ROUTES:
            filename, content_type = STATIC_ROUTES[path]
            content = files("decrl.demo").joinpath("maze_web", filename).read_bytes()
            self._respond(content, content_type)
        else:
            self._json({"error": "页面不存在。"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path not in ("/api/reset", "/api/step"):
            self._json({"error": "操作不存在。"}, HTTPStatus.NOT_FOUND)
            return
        if self.headers.get_content_type() != "application/json":
            self._json({"error": "请求需要 JSON。"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return
        demo = self.server.demo
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("请求数据长度无效。")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求数据必须是 JSON 对象。")
            with demo.lock:
                if path == "/api/reset":
                    demo.reset(data.get("seed"), data.get("difficulty", demo.env.difficulty))
                else:
                    demo.step(data.get("revision"), data.get("mode"), data.get("action"))
                state = demo.snapshot()
        except StaleRevision as exc:
            self._json({"error": str(exc)}, HTTPStatus.CONFLICT)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json({"error": "请求数据不是有效的 JSON。"}, HTTPStatus.BAD_REQUEST)
        except ValueError as exc:
            self._json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        else:
            self._json(state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local browser demo of the DecRL Maze.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--difficulty", choices=DIFFICULTY_STEPS, default=DEFAULT_DIFFICULTY)
    parser.add_argument("--observation-format", choices=("raw", "compact"))
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--device", default="cpu", help="PyTorch device for optional model inference.")
    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument("--checkpoint", type=Path, help=f"Decision model weights. Default: {DEFAULT_CHECKPOINT}")
    model_group.add_argument("--manual-only", action="store_true", help="Run without loading PyTorch or a checkpoint.")
    args = parser.parse_args()
    if args.max_length is not None and args.max_length < 1:
        parser.error("--max-length must be positive")
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        _seed(args.seed)
    except ValueError as exc:
        parser.error(str(exc))

    policy, model_note = None, None
    checkpoint = args.checkpoint or DEFAULT_CHECKPOINT
    if args.manual_only:
        model_note = "当前以手动模式运行，未加载模型。"
    elif not checkpoint.is_file():
        if args.checkpoint:
            parser.error(f"checkpoint not found: {checkpoint}")
        model_note = f"找不到默认权重 {checkpoint}，可以手动探索。"
    else:
        try:
            task = MazeTask(observation_format=args.observation_format) if args.observation_format else None
            policy = MazePolicy(checkpoint, args.device, task=task, max_length=args.max_length)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            parser.error(f"could not load the decision model: {exc}")

    demo = MazeDemo(args.seed, policy, model_note, difficulty=args.difficulty)
    with MazeServer(args.port, demo) as server:
        print(f"Maze demo: http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
