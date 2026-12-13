import unittest
from collections import deque
from unittest.mock import patch

from decrl.envs.maze import DIRECTION_OFFSETS, MazeTask
from decrl.envs.maze_env import DIFFICULTY_STEPS, MAZE_SIZE, MazeEnv, serialize_observation


TEST_LAYOUT = (("..##", "#...", "####"), (0, 1), (1, 3))


class MazeEnvTest(unittest.TestCase):
    def test_seeded_layout_is_a_connected_tree_and_reset_clears_state(self):
        env = MazeEnv()
        for seed in (0, 42, -23):
            with self.subTest(seed=seed):
                initial = env.reset(seed)
                board = env.grid
                cells = {
                    (row, col) for row, line in enumerate(board)
                    for col, tile in enumerate(line) if tile == "."
                }
                seen = {env.start}
                frontier = [env.start]
                edges = 0
                while frontier:
                    row, col = frontier.pop()
                    for dr, dc in DIRECTION_OFFSETS.values():
                        neighbor = row + dr, col + dc
                        if neighbor in cells:
                            edges += 1
                            if neighbor not in seen:
                                seen.add(neighbor)
                                frontier.append(neighbor)
                self.assertEqual(seen, cells)
                self.assertEqual(edges // 2, len(cells) - 1)
                self.assertEqual({row for row, _ in seen}, set(range(MAZE_SIZE)))
                self.assertEqual({col for _, col in seen}, set(range(MAZE_SIZE)))
                self.assertIn(env.goal, seen)
                self.assertNotEqual(env.start, env.goal)
                env.step(initial.candidates[0].id)
                self.assertEqual(env.reset(seed), initial)
                self.assertEqual(env.grid, board)
                self.assertEqual(env.events, ())
                self.assertEqual(env.total_reward, 0)

    def test_seed_and_difficulty_generate_distinct_full_size_mazes(self):
        env = MazeEnv()
        budgets = {"easy": 20, "normal": 32, "hard": 48}
        for seed in (0, 42, -23):
            baseline = env.reset(seed)
            layouts = set()
            for difficulty, (minimum, maximum) in DIFFICULTY_STEPS.items():
                with self.subTest(seed=seed, difficulty=difficulty):
                    observation = env.reset(seed, difficulty=difficulty)
                    board = env.grid
                    layouts.add(board)
                    self.assertEqual(env.difficulty, difficulty)
                    self.assertEqual(observation.max_steps, budgets[difficulty])
                    self.assertEqual(observation.remaining_steps, budgets[difficulty])
                    self.assertIn(f"within {budgets[difficulty]} physical attempts", serialize_observation(observation))
                    for edge in (board[0], board[-1], "".join(row[0] for row in board),
                                 "".join(row[-1] for row in board)):
                        self.assertGreaterEqual(edge.count("."), 3)
                    distances = {env.start: 0}
                    queue = deque([env.start])
                    while queue:
                        row, col = queue.popleft()
                        for dr, dc in DIRECTION_OFFSETS.values():
                            next_row, next_col = row + dr, col + dc
                            neighbor = (next_row, next_col)
                            if not (0 <= next_row < MAZE_SIZE and 0 <= next_col < MAZE_SIZE):
                                continue
                            if board[next_row][next_col] == "." and neighbor not in distances:
                                distances[neighbor] = distances[row, col] + 1
                                queue.append(neighbor)
                    self.assertGreaterEqual(len(distances), 37)
                    self.assertEqual(len(distances), sum(row.count(".") for row in board))
                    self.assertGreaterEqual(distances[env.goal], minimum)
                    self.assertLessEqual(distances[env.goal], maximum)
                    self.assertEqual(env.reset(seed, difficulty=difficulty), observation)
                    self.assertEqual(env.grid, board)
            self.assertEqual(len(layouts), len(DIFFICULTY_STEPS))
            self.assertEqual(env.reset(seed), baseline)

    @patch("decrl.envs.maze_env._generate_layout", return_value=TEST_LAYOUT)
    def test_collision_and_forced_backtracking_each_cost_one_attempt(self, _layout):
        env = MazeEnv()
        env.step("west", actor="manual")
        self.assertEqual(env.observe().direction_memory["east"], "open")
        for action, reason in (("north", "outside"), ("south", "wall"), ("west", "outside")):
            observation, reward, terminated, info = env.step(action)
            self.assertEqual(observation.position, (0, 0))
            self.assertEqual(reward, -0.06)
            self.assertFalse(terminated)
            self.assertEqual(info["collision_reason"], reason)

        self.assertEqual(observation.candidates, ())
        self.assertEqual(observation.forced_action, "east")
        with self.assertRaises(ValueError):
            env.step("west")
        observation, reward, terminated, info = env.step("east")
        self.assertEqual(observation.position, (0, 1))
        self.assertEqual(observation.used_steps, 5)
        self.assertEqual(reward, -0.01)
        self.assertEqual(env.total_reward, -0.2)
        self.assertFalse(terminated)
        self.assertEqual(info["event"].actor, "verified_edge_reposition")
        self.assertIn('"actor":"verified_edge_reposition"', serialize_observation(observation))

    @patch("decrl.envs.maze_env._generate_layout", return_value=TEST_LAYOUT)
    def test_success_on_last_attempt_and_budget_failure(self, _layout):
        env = MazeEnv(max_steps=3)
        for action in ("south", "east", "east"):
            observation, reward, terminated, info = env.step(action)
        self.assertTrue(terminated)
        self.assertTrue(info["success"])
        self.assertEqual(reward, 0.99)
        self.assertEqual(observation.remaining_steps, 0)
        self.assertEqual(observation.outcome, "success")
        self.assertEqual(observation.candidates, ())
        with self.assertRaises(ValueError):
            env.step("west")
        self.assertEqual(len(env.events), 3)

        self.assertEqual(env.reset(difficulty="hard").max_steps, 3)
        for action in ("north", "east", "west"):
            observation, _, terminated, info = env.step(action)
        self.assertTrue(terminated)
        self.assertFalse(info["success"])
        self.assertEqual(observation.outcome, "budget_exhausted")

    @patch("decrl.envs.maze_env._generate_layout", return_value=TEST_LAYOUT)
    def test_online_state_matches_maze_task_request_and_risk_ids(self, _layout):
        observation = MazeEnv().observe()
        task = MazeTask()
        state = serialize_observation(observation)
        request = task.build_request(state, observation.candidates)
        self.assertEqual(state.split("Local map:\n")[1].splitlines()[2][2], "A")
        self.assertEqual(request.questions["success"].kind, "noul")
        self.assertEqual([o.id for o in request.questions["move"].options], ["north", "east", "south", "west"])
        levels = task.maze_risk_levels(state, (option.id for option in observation.candidates))
        self.assertEqual({key: task.risk_options[index].id for key, index in levels.items()}, {
            "north": "collision", "east": "collision", "south": "closer", "west": "not_closer",
        })
