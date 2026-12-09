"""Evaluate a 4x4 DQN checkpoint on 50 seeds and render the final game.

Pass a checkpoint path as the first argument to override the default.
Set PLAY50_HEADLESS=1 to skip the game window.
"""
import os
import sys
import time

import torch
import gymnasium as gym

import snake_env  # noqa: F401  registers Snake-v0
from main import QNetwork

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    HERE, "runs", "best_4x4_seed0.pt"
)
SEEDS = list(range(50))
RENDER_LAST = os.environ.get("PLAY50_HEADLESS") != "1"


def load_model(env):
    net = QNetwork(env.observation_space.shape, env.action_space.n)
    net.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    return net.eval()


def play(net, seed, render=False):
    env = gym.make(
        "Snake-v0", size=4, max_steps=100,
        render_mode="human" if render else None,
    )
    obs, _ = env.reset(seed=seed)
    done = False
    steps = 0
    ret = 0.0
    info = {}
    if render:
        env.render()
        time.sleep(0.4)
    try:
        while not done:
            with torch.no_grad():
                action = int(net(torch.as_tensor(obs).unsqueeze(0)).argmax(1))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
            ret += reward
            if render and not done:
                env.render()
                time.sleep(1.0 / env.unwrapped.metadata["render_fps"])
        if render:
            env.render()
            time.sleep(1.0)
    except SystemExit:
        print("\nwindow closed - stopping the demo")
    finally:
        env.close()
    return {
        "seed": seed,
        "foods": int(info.get("foods", 0)),
        "win": bool(info.get("win", False)),
        "dead": bool(info.get("dead", False)),
        "steps": steps,
        "return": ret,
    }


def main():
    print(f"model: {MODEL}")
    env = gym.make("Snake-v0", size=4, max_steps=100)
    net = load_model(env)
    env.close()
    print("50 greedy games, seeds 0..49. The 50th game is rendered." if RENDER_LAST
          else "50 greedy games, seeds 0..49 (headless).")

    rows = []
    for i, seed in enumerate(SEEDS, 1):
        last = i == len(SEEDS)
        if last and RENDER_LAST:
            print(f"\ngame {i}/50 - seed {seed} (rendering; close the window to stop)")
        res = play(net, seed, render=last and RENDER_LAST)
        rows.append(res)
        print(f"game {i:2d}/50 | seed {seed:2d} | foods {res['foods']:2d}/15 | "
              f"win {int(res['win'])} | dead {int(res['dead'])} | steps {res['steps']:3d}")

    n = len(rows)
    wins = sum(r["win"] for r in rows)
    dead = sum(r["dead"] for r in rows)
    timeout = sum(1 for r in rows if not r["win"] and not r["dead"])
    foods = sum(r["foods"] for r in rows) / n
    print(f"\n50 games: foods {foods:.2f}/15 | wins {wins}/50 | "
          f"dead {dead}/50 | timeout {timeout}/50")
    if not RENDER_LAST:
        print("(headless: no window was opened)")


if __name__ == "__main__":
    main()
