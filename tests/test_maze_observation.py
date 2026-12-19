import unittest
from dataclasses import replace
from unittest.mock import patch

from decrl.envs.maze import MazeExample, MazeTask
from decrl.envs.maze_env import MazeEnv, serialize_observation
from decrl.envs.maze_observation import compact_state
from decrl.utils import load_tokenizer


class MazeObservationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = load_tokenizer()

    @patch("decrl.envs.maze_env._generate_layout", return_value=(("..#", "#..", "###"), (0, 1), (1, 2)))
    def test_history_tracks_moves_collisions_and_forced_backtracking(self, _layout):
        env = MazeEnv()
        start = compact_state(serialize_observation(env.observe()), self.tokenizer, 512)
        self.assertIn("recent(old->new) -\n", start)
        for direction in ("west", "north", "south", "west", "east"):
            obs, _, _, _ = env.step(direction)
        text = compact_state(serialize_observation(obs), self.tokenizer, 512)
        self.assertIn("delta=(1,1) left=27/32", text)
        self.assertIn("recent(old->new) W-move N-outside S-wall W-outside E-back\n", text)
        self.assertTrue(text.endswith("\nfull\n" + "\n".join(obs.edge_memory)))

    def test_window_slices_runs_and_preserves_absolute_coordinates(self):
        obs = MazeEnv().observe()
        for size in (16, 50):
            with self.subTest(size=size):
                rows = tuple(f"{i}:00x7,22,00x{size - 8}" for i in range(size))
                state = serialize_observation(replace(obs, position=(8, 7), edge_memory=rows))
                full = compact_state(state, self.tokenizer, 4096)
                self.assertTrue(full.endswith("\nfull\n" + "\n".join(rows)))
                prefix = full.split("\nfull\n")[0]
                expected = prefix + "\npartial cols=3..11\n" + "\n".join(
                    f"{i}:00x4,22,00x4" for i in range(4, 13)
                )
                budget = len(self.tokenizer.encode(expected))
                self.assertEqual(compact_state(state, self.tokenizer, budget), expected)
                smaller = compact_state(state, self.tokenizer, budget - 1)
                self.assertIn("partial cols=4..10", smaller)
                self.assertLess(len(self.tokenizer.encode(smaller)), budget)
                with self.assertRaisesRegex(ValueError, "needs .* tokens"):
                    compact_state(state, self.tokenizer, 10)

    def test_supervised_and_online_inputs_match(self):
        env = MazeEnv()
        obs = env.reset(384)
        for _ in range(8):
            obs, _, _, _ = env.step(obs.forced_action or obs.candidates[0].id)
        self.assertTrue(obs.candidates)
        state = serialize_observation(obs)
        raw = MazeTask()
        compact = MazeTask(observation_format="compact")
        request = raw.build_request(state, obs.candidates)
        probs = {c.id: 1 / len(obs.candidates) for c in obs.candidates}
        levels = raw.maze_risk_levels(state, probs)
        example = MazeExample(request, probs, False, {f"risk/{d}": level for d, level in levels.items()})
        original, labels = raw.collate_batch([example], self.tokenizer, max_length=512)
        train, targets = compact.collate_batch([example], self.tokenizer, max_length=512)
        online, metadata = compact.prepare_batch([request], self.tokenizer, max_length=512)
        self.assertEqual(request.state, state)
        self.assertEqual(metadata[0]["option_ids"], list(probs))
        self.assertEqual(original["state_ids"].size(1), 512)
        self.assertLess(train["state_ids"].size(1), 512)
        self.assertTrue(train["state_ids"].equal(online["state_ids"]))
        for key in ("option_ids", "option_valid_mask", "question_ids", "question_to_state"):
            self.assertTrue(train[key].equal(original[key]), key)
        for kind in ("choice", "score", "noul"):
            self.assertTrue(targets[kind].equal(labels[kind]), kind)
