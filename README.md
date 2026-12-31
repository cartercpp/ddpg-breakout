# DDPG Breakout

A Breakout agent trained from scratch in C++23 with Deep Deterministic Policy Gradient (DDPG). The actor controls the paddle’s horizontal velocity with a single continuous action. The networks, backpropagation, Adam optimizer, replay buffer and game physics use only the C++ standard library.

The included [trained policy](trained.actor) cleared **51 of 64 games** and broke **34.78 of 35 bricks per game** on the fixed evaluation set.

## Watch the agent

Use Bash, a C++23 compiler and a standard library with `<mdspan>` and `<format>`. The script defaults to `g++-16`. Use a UTF-8 terminal with ANSI color support, at least 46 columns wide and 23 rows tall.

```bash
git clone https://github.com/cartercpp/ddpg-breakout.git
cd ddpg-breakout
bash run.sh
```

The first run builds the executable and loads `trained.actor`. Press Enter to quit. To select another compatible compiler, set `CXX` on the first build, for example `CXX=g++ bash run.sh`.

## Train and evaluate

| Command | What it does |
| --- | --- |
| `bash run.sh --eval` | Evaluate the included policy without exploration noise. |
| `bash run.sh --train` | Train from scratch for 30,000 updates, then evaluate the best checkpoint. |
| `bash run.sh --watch best.actor` | Watch your trained agent. |
| `bash run.sh --eval best.actor` | Evaluate your saved checkpoint on the same 64 launches. |
| `bash run.sh --interactive` | Train from scratch. Press Enter to watch the best checkpoint so far and Enter again to exit. |

Training starts with random weights and replaces `best.actor`. Copy it elsewhere to keep a previous run. The bundled `trained.actor` stays unchanged. Both files contain inference weights only.

Every 1,000 updates, the agent plays 32 fixed validation games. The checkpoint with the most bricks broken wins, with ties decided by games cleared. Final evaluation uses 64 different launches, split evenly between leftward and rightward starts. Each game ends on a miss, a cleared board or a 2,000-step limit.

To reproduce the bundled policy’s evaluation, run `bash run.sh --eval`. Fresh training runs can vary.

```text
22.44 hits/game | 34.78 blocks/game | 51 of 64 cleared
```

## How it works

The terminal renders a 42 × 42 board. The policy observes three values from the simulator.

- The ball’s horizontal offset from the paddle center, measured in paddle widths
- The ball’s horizontal velocity
- The vertical distance to the paddle, divided by the paddle’s y-coordinate and multiplied by the ball’s vertical velocity

The agent has no direct view of the brick layout. The CNN classes in this repository are optional and unused in this configuration.

| Network | Layer sizes | Activations |
| --- | --- | --- |
| Actor | 3 → 16 → 1 | ReLU, tanh |
| Critic | 4 → 32 → 32 → 1 | ReLU, ReLU, linear |

The actor outputs a value in [−1, 1], which scales to a maximum paddle speed of three cells per step. The critic takes the three observations plus the action and predicts a single Q-value.

Training fills the replay buffer with 4,096 uniformly random actions, then adds Gaussian exploration noise with a standard deviation of 0.35. Each update samples 32 transitions. The actor and critic use Adam with learning rates of 0.0003 and 0.001 respectively. The discount factor is 0.97 and the target networks use a soft update rate of 0.005.

See [main.cpp](main.cpp) for the simulation and rewards, [ddpg.cpp](ddpg.cpp) for the training loop and [neural_network.cpp](neural_network.cpp) for the dense layers and gradients.
