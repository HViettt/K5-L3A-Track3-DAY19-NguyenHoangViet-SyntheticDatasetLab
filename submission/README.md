# Lab 19 - Grid Navigation Trajectories

## Environment and verifier

`trajectory_lab.py` generates deterministic seeded 7x7 navigation tasks. `verify` replays actions and checks bounds, walls, reaching the goal and path efficiency. Gemini/Ollama receives only position, goal, walls, legal actions and step limit; reference paths, `optimal_steps` and rewards are not passed to the policy. All trajectory verdicts and rewards come from the unchanged verifier.

## Reproduce

Python 3.12+, standard library only. From this directory:

```powershell
python -m unittest discover -s tests -v
python trajectory_lab.py --tasks 40 --attempts 8 --output data/simulator_trajectories.json
```

Live artifacts were generated with Gemini `gemini-3.5-flash-lite`, temperature 0.2, Free Tier, at least six seconds between request starts, no retries and no paid fallback. API output is nondeterministic; use the saved artifacts rather than rerunning inference to reproduce these exact results. Do not commit API keys. The key exposed during work was rotated; only the replacement key may be used.

## Results and rubric evidence

The simulator dataset contains 320 runs: 122 PASS and 198 FAIL (14 `goal_not_reached`, 184 `inefficient_trajectory`), acceptance 38.125%. `trajectories.json` and `simulator_trajectories.json` are byte-identical (SHA-256 `069ee9748b464abf0b76f2c854f171d34e58c8ac9af68f2bdef509a0095c1ec7`). Both accepted and rejected samples are included.

Live smoke (`gemini_smoke_v2.json`): 2 completed, 1 PASS / 1 FAIL (`out_of_bounds`), 22 requests, 50% acceptance. V1 retry (`gemini_v1_expansion_retry1.json`): 5 completed policy failures (3 `goal_not_reached`, 2 `out_of_bounds`) and 1 budget-truncated partial rollout; completed acceptance 0/5. The earlier V1 artifact retains one provider-interrupted partial rollout after HTTP 503. Its verifier says `goal_not_reached`, but it is classified as a provider failure, excluded from policy acceptance. Two earlier HTTP 400 attempts are also retained. Total measured request usage: 132/240. Policy V2 was not implemented or run; it is future work.

## Verification and limits

The final audit replayed 649 serialized records against `verify`; all labels, reasons, rewards and steps matched. This includes both 320-row simulator files, which are byte-identical. Removing that duplicate file leaves 329 rollout records (320 simulator, 9 live model); deduplicating by task map and action sequence gives 319 unique trajectory signatures. Two V1 records share a task/rollout seed but preserve separate observations: the original partial stopped at HTTP 503; its retry completed with `out_of_bounds`. A different retry rollout was truncated by the request cap. The 21-test regression suite passes, including verifier red-team, oracle privacy, API error handling and provider/budget-vs-policy classification. The rubric gives no numeric point breakdown, so a score estimate is not supportable. `Day19-synthetic-trajectories.pdf` was absent from the workspace; PDF-only requirements remain unverified. See `data/experiment_checkpoint.json` for checksums and run accounting.
