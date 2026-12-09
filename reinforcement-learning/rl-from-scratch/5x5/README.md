# Snake 5×5 — Editing a DQN with Astra 6.2

<div align="center">
  <img src="astra_5x5_win_seed49.gif" alt="The Astra-edited DQN fills the 5×5 Snake board on seed 49" width="100%">
</div>

The replay shows the edited checkpoint collecting all 24 food items on seed 49 with a 150-step limit.

## From 4×4 training to a direct weight edit

The original 5×5 DQN started with the convolutional layers from the [4×4 model](../4x4/) and fresh fully connected layers. It then trained on the 5×5 board for 6,000 episodes.

I gave Astra 6.2 the original checkpoint, the game rules, and a simulator. The [actual prompt](B_edit_prompt.md) allowed up to 1,000 evaluation episodes on seeds 0–999 and changes to at most 4,300 parameters. It prohibited gradient descent, training the weights, and architecture changes. The recorded audit found **3,642 of 430,019 parameters changed (0.8469%)**. Applying the [JSON patch](best_5x5_edited.patch.json) to the original reproduces every tensor in the edited checkpoint.

## Results on 100 held-out seeds

Both checkpoints used greedy actions on seeds 1000–1099 with the same 150-step limit. A win requires filling the board.

| Checkpoint | Mean food / 24 | Wins | Collisions | Step limit reached |
| --- | ---: | ---: | ---: | ---: |
| [Original](runs/best_5x5_transfer_6k_seed0.pt) | 8.35 | 0/100 | 57/100 | 43/100 |
| [Astra 6.2 edit](runs/best_5x5_edited.pt) | 21.03 | 18/100 | 3/100 | 79/100 |

On the same 100 seeds, the edited checkpoint won 73 games at 200 steps and 96 at 250 steps. This sweep used the edited checkpoint at every step limit. The GIF shows a single winning run; the table summarizes the full held-out comparison at 150 steps.

![Diagnostics comparing food collected, win rates, episode outcomes, and step limits](v3_comparison.png)

The [summary CSV](v3_summary.csv) includes the development and held-out results. The [per-seed CSV](v3_per_seed.csv) records individual episodes.

## Replay and reproduce

From this directory, install the dependencies and run the saved models.

~~~sh
python -m pip install gymnasium numpy torch pyyaml matplotlib pygame
python play50.py
PLAY50_HEADLESS=1 python play50.py runs/best_5x5_transfer_6k_seed0.pt
python eval_v3.py
~~~

`play50.py` uses the edited checkpoint by default, plays seeds 0–49, and renders the final game. `eval_v3.py` audits both checkpoints and regenerates the chart, CSVs, and an HTML report.

To train a new baseline, run `python main.py`. The included `config.yml` loads the published 4×4 checkpoint from the sibling directory and saves the new run under a separate name.
