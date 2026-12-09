# Snake 4×4 — DQN From Scratch

<div align="center">
  <img src="4x4_dqn_win_seed49.gif" alt="A trained DQN fills the 4×4 Snake board" width="100%">
</div>

The replay shows one winning game on seed 49. The snake collects all 15 food items and fills the board.

This project implements a self made Gymnasium Snake environment and trains a Deep Q-Network in PyTorch using experience replay and a target network.

- `snake_env.py` defines the environment, rewards, and rendering.
- `main.py` trains and evaluates the DQN and writes checkpoints to `runs/`.
- `config.yml` sets the training parameters for the 4×4 baseline.
- `play50.py` evaluates a checkpoint on seeds 0–49 and renders the last game.

## Replay the trained model

From this directory, install the dependencies and run the included [checkpoint](runs/best_4x4_seed0.pt).

~~~sh
python -m pip install gymnasium numpy torch pyyaml matplotlib pygame
python play50.py
~~~

Set `PLAY50_HEADLESS=1` to evaluate without opening the game window.

## Train your own model

~~~sh
python main.py 4x4_retrain
python play50.py runs/best_4x4_retrain_seed0.pt
~~~
