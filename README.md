# DDPG paddle agent

Extract into a fresh folder. Run these commands inside the DDPG directory using Bash and g++-16 with C++23 mdspan support. The first run builds the executable. Use a UTF-8 terminal with at least 46 columns and 23 rows.

| Command | Behavior |
| --- | --- |
| `bash run.sh` | Watch the included trained.actor. Press Enter to exit. |
| `bash run.sh --eval` | Evaluate the included policy on 64 fixed launches without exploration. |
| `bash run.sh --train` | Train from scratch for 30,000 updates and evaluate the best checkpoint. |
| `bash run.sh --watch best.actor` | Watch your own saved policy. |
| `bash run.sh --interactive` | Train from scratch. Press Enter to watch the best checkpoint so far, then Enter to exit. |

Training replaces best.actor in this directory. Copy it elsewhere to keep a run. The bundled trained.actor stays untouched. Both are inference weights only. Every training run starts with random weights. The training display measures the current policy on 32 fixed launches every 1,000 updates. The checkpoint maximizes blocks broken, breaking ties by games cleared. The final evaluation uses 64 different launches and a 2,000-step cap per game.

## What changed

The 42 × 42 board is still rendered. The actor observes three simulator features instead of four pixel frames. They are the ball's horizontal offset from paddle center in paddle widths, the ball's horizontal velocity, and its normalized vertical distance to the paddle multiplied by its vertical velocity. The policy has no access to future trajectories. It learns a continuous velocity with DDPG. The brick layout is omitted from the observations. The original CNN classes remain available.

The actor uses 3 → 16 → 1 with ReLU and tanh. The critic uses 4 → 32 → 32 → 1 with ReLU hidden layers and a linear output. Dense output weights start in ±0.003. Replay starts with 4,096 uniform random actions, followed by Gaussian exploration with standard deviation 0.35. Each update uses 32 transitions. The reward terms are unchanged. Six physics substeps keep ball motion independent of paddle speed before contact. A time limit truncates a rollout without marking it terminal.
