import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from decrl.envs.maze import MazeTask


class MazeChoiceMixTest(unittest.TestCase):
    def test_one_open_action(self):
        probs = {"north": 0.07, "south": 0.53, "west": 0.40}
        risks = {"risk/north": 2, "risk/south": 2, "risk/west": 1}
        for alpha, expected in (
            (0.0, (0.07, 0.53, 0.40)),
            (0.5, (0.035, 0.265, 0.70)),
            (0.75, (0.0175, 0.1325, 0.85)),
            (1.0, (0.0, 0.0, 1.0)),
        ):
            with self.subTest(alpha=alpha):
                mixed = MazeTask(choice_mix_alpha=alpha).mix_choice_probs(probs, risks)
                self.assertEqual(list(mixed), list(probs))
                for actual, target in zip(mixed.values(), expected, strict=True):
                    self.assertAlmostEqual(actual, target)

    def test_multiple_open_actions_and_reordered_risk_options(self):
        task = MazeTask(choice_mix_alpha=1, risk_options=MazeTask().risk_options[::-1])
        risks = {"risk/east": 0, "risk/south": 2, "risk/west": 1}
        mixed = task.mix_choice_probs({"east": 0.07, "south": 0.36, "west": 0.57}, risks)
        self.assertEqual(mixed["east"], 0)
        self.assertAlmostEqual(mixed["south"], 0.36 / 0.93)
        self.assertAlmostEqual(mixed["west"], 0.57 / 0.93)

    def test_zero_teacher_mass_on_open_actions(self):
        probs = {"north": 1.0, "east": 0.0, "west": 0.0}
        risks = {"risk/north": 2, "risk/east": 1, "risk/west": 0}
        self.assertEqual(
            MazeTask().mix_choice_probs(probs, risks),
            {"north": 0.5, "east": 0.25, "west": 0.25},
        )

    def test_all_blocked_or_all_open(self):
        probs = {"north": 0.4, "west": 0.6}
        for risks in ({"risk/north": 2, "risk/west": 2}, {"risk/north": 0, "risk/west": 1}):
            with self.subTest(risks=risks):
                self.assertEqual(MazeTask().mix_choice_probs(probs, risks), probs)

    def test_invalid_alpha(self):
        for alpha in (-0.1, 1.1, math.inf, -math.inf, math.nan):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                MazeTask(choice_mix_alpha=alpha)

    def test_only_train_choice_changes_and_follows_candidate_order(self):
        row = {
            "family_id": "unified_maze",
            "state": (
                "Maze task: reach goal [3,3]\nAgent coordinate: (1,3)\n"
                "Local map:\nXXXXX\n#####\n..A..\n.####\n.#..."
            ),
            "questions": {"action": {
                "instructions": "Move",
                "criteria": {"west": "Left", "north": "Up", "south": "Down"},
            }},
            "teacher": {"native_probs": {"action": {"north": 7, "south": 53, "west": 40}}},
            "metadata": {"episode_success": False},
        }
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            for split in ("train", "dev", "calibration", "test", "ood"):
                with self.subTest(split=split):
                    (data / f"{split}.jsonl").write_text(json.dumps(row), encoding="utf-8")
                    example, = MazeTask().load_split(data, split)
                    options = example.request.questions["move"].options
                    self.assertEqual([option.id for option in options], ["west", "north", "south"])
                    expected = (0.70, 0.035, 0.265) if split == "train" else (0.40, 0.07, 0.53)
                    self.assertEqual(tuple(example.choice_probs.values()), expected)
                    self.assertFalse(example.success)
                    self.assertEqual(example.risk_levels, {"risk/west": 1, "risk/north": 2, "risk/south": 2})
