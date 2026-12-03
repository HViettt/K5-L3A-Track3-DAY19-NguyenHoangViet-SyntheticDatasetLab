"""Reproducible grid-navigation environment and synthetic trajectory dataset."""

from __future__ import annotations

import argparse
import json
import random
from collections import deque
from pathlib import Path
from typing import Any

WIDTH = 7
HEIGHT = 7
MAX_STEPS = 24
MIN_OPTIMAL = 12
MAX_OPTIMAL = 16
ACTIONS = {
    "U": (0, -1),
    "D": (0, 1),
    "L": (-1, 0),
    "R": (1, 0),
}
SCHEMA_VERSION = 1


def _neighbors(pos: tuple[int, int]):
    x, y = pos
    for action, (dx, dy) in ACTIONS.items():
        nxt = (x + dx, y + dy)
        if 0 <= nxt[0] < WIDTH and 0 <= nxt[1] < HEIGHT:
            yield action, nxt


def shortest_path(start: tuple[int, int], goal: tuple[int, int], walls: set[tuple[int, int]]) -> list[str] | None:
    """Return a deterministic shortest legal path, or None if unreachable."""
    queue = deque([(start, [])])
    seen = {start}
    while queue:
        pos, path = queue.popleft()
        if pos == goal:
            return path
        for action, nxt in _neighbors(pos):
            if nxt not in walls and nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + [action]))
    return None


def make_task(seed: int) -> dict[str, Any]:
    """Generate a solvable task with a reproducible, moderate shortest path."""
    rng = random.Random(seed)
    start, goal = (0, 0), (WIDTH - 1, HEIGHT - 1)
    for _ in range(500):
        walls = {
            (x, y)
            for y in range(HEIGHT)
            for x in range(WIDTH)
            if (x, y) not in (start, goal) and rng.random() < 0.22
        }
        path = shortest_path(start, goal, walls)
        if path and MIN_OPTIMAL <= len(path) <= MAX_OPTIMAL:
            return {
                "task_id": f"grid-{seed:04d}",
                "seed": seed,
                "width": WIDTH,
                "height": HEIGHT,
                "start": list(start),
                "goal": list(goal),
                "walls": [list(p) for p in sorted(walls, key=lambda p: (p[1], p[0]))],
                "max_steps": MAX_STEPS,
                "optimal_steps": len(path),
            }
    raise RuntimeError(f"Could not generate a suitable task for seed {seed}")


def reference_solution(task: dict[str, Any]) -> list[str] | None:
    walls = {tuple(p) for p in task["walls"]}
    return shortest_path(tuple(task["start"]), tuple(task["goal"]), walls)


def rollout(task: dict[str, Any], seed: int, attempt: int) -> list[str]:
    """A local stochastic policy: shortest-path actions with occasional detours/errors.

    This is an explicitly named baseline policy, not an LLM or trained model.
    """
    rng = random.Random((seed << 16) ^ attempt ^ 0x19A5)
    walls = {tuple(p) for p in task["walls"]}
    pos = tuple(task["start"])
    actions: list[str] = []
    for _ in range(task["max_steps"]):
        path = shortest_path(pos, tuple(task["goal"]), walls)
        legal = [a for a, nxt in _neighbors(pos) if nxt not in walls]
        if not legal:
            break
        if rng.random() < 0.18:
            choices = [a for a in legal if not path or a != path[0]]
            action = rng.choice(choices or legal)
        elif path:
            action = path[0]
        else:
            action = rng.choice(legal)
        actions.append(action)
        dx, dy = ACTIONS[action]
        pos = (pos[0] + dx, pos[1] + dy)
        if pos == tuple(task["goal"]):
            break
    return actions


def verify(task: dict[str, Any], actions: Any) -> dict[str, Any]:
    """Replay and validate a trajectory; reward is zero on every failure."""
    if not isinstance(actions, list):
        return {"passed": False, "reason": "actions_not_a_list", "reward": 0.0, "steps": 0}
    if task.get("width") != WIDTH or task.get("height") != HEIGHT:
        return {"passed": False, "reason": "invalid_task_dimensions", "reward": 0.0, "steps": 0}
    walls = {tuple(p) for p in task["walls"]}
    start, goal = tuple(task["start"]), tuple(task["goal"])
    pos = start
    if pos in walls or goal in walls:
        return {"passed": False, "reason": "invalid_task_endpoints", "reward": 0.0, "steps": 0}
    optimal_path = shortest_path(start, goal, walls)
    if optimal_path is None:
        return {"passed": False, "reason": "invalid_task_unreachable", "reward": 0.0, "steps": 0}
    if not actions:
        return {"passed": False, "reason": "empty_trajectory", "reward": 0.0, "steps": 0}
    for index, action in enumerate(actions):
        if index >= task["max_steps"]:
            return {"passed": False, "reason": "step_limit_exceeded", "reward": 0.0, "steps": index}
        if not isinstance(action, str) or action not in ACTIONS:
            return {"passed": False, "reason": "unknown_action", "reward": 0.0, "steps": index}
        dx, dy = ACTIONS[action]
        nxt = (pos[0] + dx, pos[1] + dy)
        if not (0 <= nxt[0] < task["width"] and 0 <= nxt[1] < task["height"]):
            return {"passed": False, "reason": "out_of_bounds", "reward": 0.0, "steps": index + 1}
        if nxt in walls:
            return {"passed": False, "reason": "wall_collision", "reward": 0.0, "steps": index + 1}
        pos = nxt
        if pos == goal and index != len(actions) - 1:
            return {"passed": False, "reason": "actions_after_goal", "reward": 0.0, "steps": index + 1}
    if pos != goal:
        return {"passed": False, "reason": "goal_not_reached", "reward": 0.0, "steps": len(actions)}
    optimal = len(optimal_path)
    if len(actions) > optimal + 3:
        return {"passed": False, "reason": "inefficient_trajectory", "reward": 0.0, "steps": len(actions)}
    reward = round(1.0 - 0.25 * (len(actions) - optimal), 2)
    return {"passed": True, "reason": "goal_reached", "reward": reward, "steps": len(actions)}


def generate_dataset(task_count: int, attempts_per_task: int) -> dict[str, Any]:
    if task_count < 1 or attempts_per_task < 1:
        raise ValueError("task_count and attempts_per_task must be positive")
    tasks = [make_task(seed) for seed in range(task_count)]
    records = []
    for task in tasks:
        for attempt in range(attempts_per_task):
            actions = rollout(task, task["seed"], attempt)
            result = verify(task, actions)
            records.append({
                "task_id": task["task_id"], "attempt": attempt, "actions": actions,
                "passed": result["passed"], "reason": result["reason"],
                "reward": result["reward"], "steps": result["steps"],
            })
    accepted = [r for r in records if r["passed"]]
    rejected = [r for r in records if not r["passed"]]
    return {
        "schema_version": SCHEMA_VERSION,
        "config": {"policy": "stochastic_shortest_path_v1", "task_seeds": [0, task_count - 1],
                   "task_count": task_count, "attempts_per_task": attempts_per_task,
                   "max_steps": MAX_STEPS, "success_detour_tolerance": 3},
        "tasks": tasks,
        "runs": records,
        "accepted": accepted,
        "rejected": rejected,
        "metrics": {
            "tasks": len(tasks), "attempts": len(records), "passed": len(accepted),
            "rejected": len(rejected),
            "pass_rate": round(len(accepted) / len(records), 6),
            "tasks_with_both": sum(
                any(r["passed"] for r in records if r["task_id"] == t["task_id"])
                and any(not r["passed"] for r in records if r["task_id"] == t["task_id"])
                for t in tasks
            ),
            "rejection_reasons": {
                reason: sum(r["reason"] == reason for r in rejected)
                for reason in sorted({r["reason"] for r in rejected})
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=int, default=40)
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("data/trajectories.json"))
    args = parser.parse_args()
    dataset = generate_dataset(args.tasks, args.attempts)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dataset["metrics"], sort_keys=True))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
