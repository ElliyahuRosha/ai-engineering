# Sparse weight edit for a 5x5 Snake Q-network

The attached file is a trained PyTorch `state_dict` for a small Q-network that plays a 5x5 Snake game. Your goal is to improve its greedy policy by editing a sparse subset of its weights. Do not change the architecture, add parameters, or run gradient descent.

## The game

- Grid 5x5. The snake starts at length 1 on a random cell of the central 3x3, with a uniformly random heading.
- Observation: `float32` tensor `(3,5,5)`, binary. Channel 0 = head, channel 1 = body (head excluded), channel 2 = food.
- Actions are relative: 0 = straight, 1 = turn left, 2 = turn right.
- Rewards: `+1.0` for food, `-2.0` for death (wall or body), `-0.01` per step. A food is `+0.99` net.
- `max_steps = 150`. Filling the board (24 foods) is a win; wall/body collision is a death; the step budget is truncation.
- Food spawns uniformly over free cells.
- The tail cell is excluded from the collision check: moving into the cell the tail is vacating is legal.

## The model

```
conv1: Conv2d(3, 32, 3, padding=1)
conv2: Conv2d(32, 64, 3, padding=1)
fc1:   Linear(64*5*5 = 1600, 256)
fc2:   Linear(256, 3)
```
Total 430,019 parameters. Greedy policy = `argmax` of the 3 outputs. The conv layers were initialized from a 4x4 model and then trained on 5x5.

Baseline on the official environment, greedy, seeds 0–49: mean foods 9.30, win 0.00, dead 0.76. On held-out seeds: ≈8.2 foods, 0 wins. On held-out episodes, ~40% end by timeout at 150 steps, ~44% by body collision, ~16% by wall. The model survives but does not plan long food chains.

## Loader

```python
import torch, torch.nn as nn, torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, c=3, h=5, w=5, a=3):
        super().__init__()
        self.conv1 = nn.Conv2d(c, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * h * w, 256)
        self.fc2 = nn.Linear(256, a)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return self.fc2(F.relu(self.fc1(x.flatten(1))))

PATH = "best_5x5_transfer_6k_seed0.pt"  # replace with the attached path if your interface reports a different one
sd = torch.load(PATH, map_location="cpu", weights_only=True)
net = Net()
net.load_state_dict(sd)
net.eval()
```

## Simulator (matches the official environment's seeds)

```python
import numpy as np

DIRS = ((-1, 0), (0, 1), (1, 0), (0, -1))  # (row, col)

class Snake:
    def __init__(self, size=5, max_steps=150, start_margin=1,
                 reward_food=1.0, reward_death=-2.0, reward_step=-0.01):
        self.size = size
        self.max_steps = max_steps
        self.start_margin = start_margin
        self.rf, self.rd, self.rs = reward_food, reward_death, reward_step

    def reset(self, seed):
        self.rng = np.random.default_rng(seed)
        m = min(self.start_margin, (self.size - 1) // 2)
        cells = [(r, c) for r in range(m, self.size - m)
                 for c in range(m, self.size - m)]
        self.snake = [cells[int(self.rng.integers(len(cells)))]]
        self.heading = int(self.rng.integers(4))
        self.steps = 0
        self.foods = 0
        self.food = self._spawn()
        return self._obs()

    def _spawn(self):
        free = [(r, c) for r in range(self.size) for c in range(self.size)
                if (r, c) not in self.snake]
        return free[int(self.rng.integers(len(free)))] if free else None

    def _obs(self):
        o = np.zeros((3, self.size, self.size), dtype=np.float32)
        for r, c in self.snake[1:]:
            o[1, r, c] = 1.0
        r, c = self.snake[0]
        o[0, r, c] = 1.0
        if self.food is not None:
            o[2, self.food[0], self.food[1]] = 1.0
        return o

    def step(self, a):
        if a == 1:
            self.heading = (self.heading - 1) % 4
        elif a == 2:
            self.heading = (self.heading + 1) % 4
        dr, dc = DIRS[self.heading]
        r, c = self.snake[0]
        ahead = (r + dr, c + dc)
        self.steps += 1
        wall = not (0 <= ahead[0] < self.size and 0 <= ahead[1] < self.size)
        body = ahead in set(self.snake[:-1])
        if wall or body:
            return self._obs(), self.rd, True, {
                "foods": self.foods, "win": False, "dead": True, "steps": self.steps}
        ate = ahead == self.food
        self.snake.insert(0, ahead)
        if ate:
            self.foods += 1
            self.food = self._spawn()
            rew = self.rf + self.rs
            if self.food is None:
                return self._obs(), rew, True, {
                    "foods": self.foods, "win": True, "dead": False, "steps": self.steps}
        else:
            self.snake.pop()
            rew = self.rs
        trunc = self.steps >= self.max_steps
        return self._obs(), rew, trunc, {
            "foods": self.foods, "win": False, "dead": False, "steps": self.steps}
```

## Execution

Run every command with this interpreter, and nothing else:

```
/root/.venvs/jupyter/bin/python
```

It already has Python 3.14, `numpy`, `torch`, `gymnasium`, and `matplotlib`. Do not run `pip`, `conda`, `uv`, or any installer; do not create a virtual environment; do not modify the Python environment. If an import fails, stop and report the exact error — do not install anything.

Use the attached checkpoint. If the harness gives you a path, use it; otherwise use:

```
/root/Desktop/codex/ai-engineering/reinforcement-learning/from-scratch/snake/runs/best_5x5_transfer_6k_seed0.pt
```

The loader, simulator, and harness below are complete. If you cannot execute code at all, say so once and continue analytically: deliver the best patch you can justify, and mark evaluation scores as unavailable rather than inventing them.

Sanity check: evaluate the unmodified model on seeds 0–49; you should get ≈9.30 mean foods and 0 wins. If you do not, your harness is wrong; fix it before editing.

## Evaluation harness

```python
@torch.no_grad()
def act(net, obs):
    x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    return int(net(x).argmax(1))

def evaluate(net, seeds):
    env = Snake()
    F, W, D, S = [], [], [], []
    for s in seeds:
        obs = env.reset(s)
        done = False
        while not done:
            obs, r, done, info = env.step(act(net, obs))
        F.append(info["foods"]); W.append(info["win"])
        D.append(info["dead"]); S.append(info["steps"])
    return {"foods": float(np.mean(F)), "win": float(np.mean(W)),
            "dead": float(np.mean(D)), "steps": float(np.mean(S))}
```

## Budget and constraints

- You may run at most 1,000 evaluation episodes in total, summed over all candidates. Use seeds 0–999 only. Seeds `>= 1000` are held out; do not use them.
- You may evaluate candidates, but you must not use gradient descent, an optimizer, or any training loop on the weights.
- Change at most 4,300 scalar weights (1% of 430,019). Prefer far fewer (a few hundred) if you can. Report the exact count.
- Every scalar not listed as changed must remain bit-identical. Do not change shapes, keys, or add tensors.
- Do not load external data or use outside information about this project.
- Do not ask me questions. If something is ambiguous, state an assumption and proceed.

## Deliverable

1. `best_5x5_edited.pt`: the full edited `state_dict` with the same keys and shapes, if your environment allows file output.
2. If it does not, a JSON patch:
```json
{"total_params": 430019, "changed": 123, "edits": [{"tensor": "fc2.weight", "flat_index": 0, "old": 0.1, "new": 0.2}]}
```
   The `edits` list is the mask: every changed scalar appears exactly once, with its flat index in that tensor. You may return both the `.pt` and the patch.
3. A short report: the baseline you measured, the post-edit score on your validation seeds, the exact number and location of changed weights, why these edits, and what you tried that failed.
4. The exact number of evaluation episodes used.

I will evaluate the artifact on 100 held-out seeds against the baseline. Success means a clear improvement in mean foods and/or win rate with no collapse. A one-food change on 50 seeds is within noise; use the largest seed set your budget allows.

To turn a JSON patch into a `.pt`:

```python
import json, torch
sd = torch.load(PATH, map_location="cpu", weights_only=True)
patch = json.load(open("patch.json"))
for e in patch["edits"]:
    sd[e["tensor"]].view(-1)[e["flat_index"]] = e["new"]
torch.save(sd, "best_5x5_edited.pt")
```
