import unittest

from trajectory_lab import generate_dataset, make_task, reference_solution, verify


class EnvironmentTests(unittest.TestCase):
    def test_reset_is_seed_deterministic_and_solvable(self):
        self.assertEqual(make_task(7), make_task(7))
        task = make_task(7)
        path = reference_solution(task)
        self.assertIsNotNone(path)
        self.assertTrue(verify(task, path)["passed"])

    def test_verifier_catches_edge_cases(self):
        task = make_task(0)
        cases = [
            ([], "empty_trajectory"),
            (["X"], "unknown_action"),
            (["U"], "out_of_bounds"),
            (["R"], "goal_not_reached"),
            (["R", "L"], "goal_not_reached"),
            (None, "actions_not_a_list"),
            ([[]], "unknown_action"),
        ]
        for actions, reason in cases:
            with self.subTest(actions=actions):
                self.assertEqual(verify(task, actions)["reason"], reason)
                self.assertEqual(verify(task, actions)["reward"], 0.0)

    def test_verifier_rejects_collision_post_goal_and_reward_hack(self):
        task = make_task(0)
        path = reference_solution(task)
        self.assertEqual(verify(task, path)["reward"], 1.0)
        self.assertEqual(verify(task, path + ["U"])["reason"], "actions_after_goal")

        blocked = dict(task, walls=[[1, 0]])
        self.assertEqual(verify(blocked, ["R"])["reason"], "wall_collision")

        inflated_metadata = dict(task, optimal_steps=1000)
        self.assertEqual(verify(inflated_metadata, path)["reward"], 1.0)

        straight = {
            "width": 7, "height": 7, "start": [0, 0], "goal": [6, 0],
            "walls": [], "max_steps": 24, "optimal_steps": 6,
        }
        loop = ["R", "L"] * 2 + ["R"] * 6
        self.assertEqual(verify(straight, loop)["reason"], "inefficient_trajectory")

    def test_generated_data_counts_reconcile_and_reproduce(self):
        first = generate_dataset(12, 8)
        second = generate_dataset(12, 8)
        self.assertEqual(first, second)
        metrics = first["metrics"]
        self.assertEqual(metrics["attempts"], metrics["passed"] + metrics["rejected"])
        self.assertEqual(len(first["accepted"]), metrics["passed"])
        self.assertEqual(len(first["rejected"]), metrics["rejected"])
        self.assertGreater(metrics["passed"], 0)
        self.assertGreater(metrics["rejected"], 0)


if __name__ == "__main__":
    unittest.main()
