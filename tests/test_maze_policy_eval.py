import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from minimind.model.model_minimind import MiniMindConfig

from decrl.demo.maze import MazePolicy
from decrl.evaluator.compare_maze_policies import compare
from decrl.evaluator.eval_maze_policy import rollout
from decrl.model.model_decision import DecisionModel


class MazePolicyEvaluationTests(unittest.TestCase):
    @torch.inference_mode()
    def test_unfiltered_greedy_play_and_paired_replay(self):
        model = DecisionModel(MiniMindConfig(hidden_size=32, num_hidden_layers=1), encoder="cross")
        for p in model.choice_head.parameters():
            p.zero_()
        metadata = dict(observation_format="compact", max_length=512)
        with patch.object(DecisionModel, "from_checkpoint", return_value=(model, metadata)):
            policy = MazePolicy(Path("test.pth"), "cpu")
        self.assertEqual(policy.task.observation_format, "compact")
        result = rollout(policy, episodes=8, batch_size=4)
        self.assertTrue(all(actions[0] == "north" for actions in result["trajectories"]))
        self.assertGreater(result["counts"]["first_collisions"], 0)
        self.assertEqual(result["diagnostics"]["wall_drop_mean"], 0)
        result.update(checkpoint="test", encoder="cross", lora=None, offline={})
        rows = list(compare([result, result]))
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[1]["added_wins"], 0)
        with self.assertRaisesRegex(ValueError, "same maps"):
            list(compare([result, dict(result, maps="mismatch")]))
