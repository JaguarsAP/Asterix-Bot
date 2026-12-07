# Asterix-Bot

Deep Q-learning agents for the MinAtar Asterix environment. The project compares a spatial CNN with agents that use structured, hand-engineered facts.

## V2 results and observed gap

The committed 500,000-step V2 runs show that the fact agent learned very little compared with the spatial CNN. The table reports the mean across training seeds 42–46 from `results/experiment_summary_500000.csv`.

| V2 agent | Best checkpoint reward | Final reward | Final median reward | Final mean episode length |
| --- | ---: | ---: | ---: | ---: |
| Fact MLP | 1.37 | 1.07 | 0.80 | 118.57 |
| Spatial CNN | 22.25 | 16.47 | 12.60 | 397.51 |

The fact agent's final reward was about 15 times lower than the CNN's, and its episodes were much shorter. Its reward did not improve reliably with more training. This suggests that the limitation was not only network capacity: the fact representation made the agent infer useful distances, collision risk, and action consequences from raw coordinates.

V1 source used a 34-value observation and a dense MLP. V2 expanded this to 50 values by recording presence, position, and direction separately for enemy and gold on each lane, and added batch normalization to a deeper MLP. The tracked results include V2 runs, but no V1 evaluation CSVs or archived V1 checkpoints, so a numeric V1 comparison is not available in this checkout.

## Fact V3 changes

V3 is designed to give the fact agent a more useful, game-specific view while preserving a compact vector input. It replaces the V2 batch-normalized MLP and 50-value input with a 111-value observation and a structured network:

- A shared lane encoder processes the same ten relative features for each of the eight playable lanes. Learned lane embeddings preserve row identity, and a residual fusion head combines lane representations with global and action-specific context.
- Per-lane facts include entity type and presence, position, direction, horizontal and vertical distance from the player, whether the entity is moving toward the player's column, and its projected horizontal distance after one movement.
- Global facts summarize player position, enemy/gold counts, and nearest enemy/gold Manhattan distance.
- For each of the five actions (stay, left, up, right, down), the observation includes the nearest current and one-cell-projected enemy and gold distances, plus an immediate enemy-collision indicator. These are geometric estimates, not claims about the environment's hidden movement timers.
- At the left and right spawn edges the trail channel can be off-screen. V3 infers direction from the spawn edge in that case instead of treating direction as unknown.
- Layer normalization and a residual head replace batch normalization. This avoids dependence on batch statistics for a replay-driven, non-stationary task and supports single-state action selection.

The richer sensors give the model immediate signals for action safety and reward opportunity that would otherwise have to be inferred from separate coordinates. The shared lane encoder also reuses the same feature logic across rows instead of learning unrelated weights for each lane.

V3 results are pending a new training run; no V3 performance is claimed yet. `scripts/run_fact_experiments.ps1` runs five fact-only seeds (42–46) for 750,000 environment steps and writes V3-specific result and checkpoint names so it does not overwrite the V2 files. This is a longer run than the existing baseline and remains suitable for a several-hour CPU training budget.
