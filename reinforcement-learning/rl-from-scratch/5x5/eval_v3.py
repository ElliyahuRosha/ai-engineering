#!/usr/bin/env python3
"""Verify the prompt-B agent's edited 5x5 checkpoint against the original.

Audits the 0.847% weight edit and the patch JSON, evaluates greedy rollouts on
the agent's development seeds (755-999) and on truly held-out seeds (1000-1099),
and measures how the win rate depends on the step budget.
"""
import json
import os

import numpy as np
import torch
import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
import snake_env  # noqa: F401
import main as M

ORIG = os.path.join(HERE, "runs", "best_5x5_transfer_6k_seed0.pt")
EDIT = os.path.join(HERE, "runs", "best_5x5_edited.pt")
PATCH = os.path.join(HERE, "best_5x5_edited.patch.json")
DEV = list(range(755, 1000))
HELD = list(range(1000, 1100))
COLORS = {"original": "#6b7280", "edited": "#0f766e"}


def load(path, env):
    net = M.QNetwork(env.observation_space.shape, env.action_space.n)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.eval()


def evaluate(net, seeds, max_steps):
    env = gym.make("Snake-v0", size=5, max_steps=max_steps)
    rows = []
    for s in seeds:
        obs, _ = env.reset(seed=s)
        done = False
        steps = 0
        ret = 0.0
        info = {}
        while not done:
            with torch.no_grad():
                a = int(net(torch.as_tensor(obs).unsqueeze(0)).argmax(1))
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
            ret += r
            steps += 1
        rows.append({
            "seed": s, "foods": int(info["foods"]), "win": int(bool(info["win"])),
            "dead": int(bool(info["dead"])), "trunc": int(bool(trunc)),
            "steps": steps, "return": ret,
        })
    env.close()
    return rows


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


def summarize(rows):
    f = np.array([r["foods"] for r in rows], float)
    s = np.array([r["steps"] for r in rows], float)
    lo, hi = boot_ci(f)
    return {
        "n": len(rows), "foods": float(f.mean()), "lo": float(lo), "hi": float(hi),
        "median": float(np.median(f)), "max": float(f.max()),
        "win": float(np.mean([r["win"] for r in rows])),
        "dead": float(np.mean([r["dead"] for r in rows])),
        "trunc": float(np.mean([r["trunc"] for r in rows])),
        "steps": float(s.mean()), "spf": float(s.sum() / max(f.sum(), 1.0)),
    }


def audit():
    base = torch.load(ORIG, map_location="cpu", weights_only=True)
    edit = torch.load(EDIT, map_location="cpu", weights_only=True)
    total = sum(v.numel() for v in base.values())
    changed = sum(int((edit[k] != base[k]).sum()) for k in base)
    patch = json.load(open(PATCH, encoding="utf-8"))
    applied = {k: v.clone() for k, v in base.items()}
    old_ok = True
    seen = set()
    for e in patch["edits"]:
        flat = applied[e["tensor"]].view(-1)
        if float(flat[e["flat_index"]]) != float(e["old"]):
            old_ok = False
        flat[e["flat_index"]] = float(e["new"])
        seen.add((e["tensor"], e["flat_index"]))
    patch_ok = all(torch.equal(applied[k], edit[k]) for k in base)
    return {
        "total": total, "changed": changed, "pct": 100 * changed / total,
        "keys_ok": set(base) == set(edit),
        "shapes_ok": all(tuple(base[k].shape) == tuple(edit[k].shape) for k in base),
        "dtypes_ok": all(base[k].dtype == edit[k].dtype for k in base),
        "max_delta": max(float((edit[k] - base[k]).abs().max()) for k in base),
        "patch_edits": len(patch["edits"]), "patch_ok": patch_ok, "old_ok": old_ok,
        "unique": len(seen), "patch_changed": patch.get("changed"),
    }


def plot(results, sweep, path):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.patch.set_facecolor("white")

    ax = axes[0, 0]
    sets = ["755-999\n(agent dev)", "1000-1099\n(held-out)"]
    x = np.arange(2)
    w = 0.36
    for i, model in enumerate(("original", "edited")):
        ms = [results[(model, "dev")]["foods"], results[(model, "held")]["foods"]]
        los = [results[(model, "dev")]["lo"], results[(model, "held")]["lo"]]
        his = [results[(model, "dev")]["hi"], results[(model, "held")]["hi"]]
        err = [[m - l for m, l in zip(ms, los)], [h - m for m, h in zip(ms, his)]]
        ax.bar(x + (i - 0.5) * w, ms, w, yerr=err, capsize=4,
               color=COLORS[model], label=model)
        for j, v in enumerate(ms):
            ax.text(x[j] + (i - 0.5) * w, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, sets)
    ax.set_ylabel("mean foods (95% CI)")
    ax.set_ylim(0, 26)
    ax.set_title("Foods per episode (max_steps=150)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[0, 1]
    names = ["original", "edited"]
    win = [results[(n, "held")]["win"] for n in names]
    dead = [results[(n, "held")]["dead"] for n in names]
    trunc = [results[(n, "held")]["trunc"] for n in names]
    ax.bar(names, win, color="#16a34a", label="win")
    ax.bar(names, dead, bottom=win, color="#dc2626", label="dead")
    ax.bar(names, trunc, bottom=np.array(win) + np.array(dead), color="#f59e0b", label="timeout")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("fraction of episodes")
    ax.set_title("Outcomes on held-out seeds 1000-1099 (max_steps=150)")
    ax.legend(loc="lower right", fontsize=8)
    for i, v in enumerate(win):
        ax.text(i, 1.02, f"win {v:.0%}", ha="center", va="bottom", fontsize=9)

    ax = axes[1, 0]
    steps = [s["max_steps"] for s in sweep]
    wins = [s["win"] for s in sweep]
    ax.bar([str(s) for s in steps], wins, color=COLORS["edited"])
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    ax.set_xlabel("max_steps")
    ax.set_ylabel("win rate, held-out 1000-1099")
    ax.set_title("The policy is near-perfect if it is given time")
    ax.set_ylim(0, 1.05)
    for i, v in enumerate(wins):
        ax.text(i, v, f"{v:.0%}", ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1, 1]
    for label, key, color, ls in (
        ("original, 150", ("original", "held_rows"), COLORS["original"], "-"),
        ("edited, 150", ("edited", "held_rows"), COLORS["edited"], "-"),
        ("edited, 250", ("edited", "held250_rows"), COLORS["edited"], "--"),
    ):
        f = np.sort([r["foods"] for r in results[key]])
        ax.step(f, np.arange(1, len(f) + 1) / len(f), where="post", color=color,
                linestyle=ls, label=label)
    ax.set_xlabel("foods")
    ax.set_ylabel("ECDF")
    ax.set_title("Foods distribution, held-out 1000-1099")
    ax.set_xlim(-0.5, 24.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("Prompt-B edit vs original (3,642 / 430,019 weights = 0.847%)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def write_html(results, audit_d, sweep, path):
    def row(model, tag):
        s = results[(model, tag)]
        return (f"<tr><td>{model}</td><td>{tag}</td><td>{s['n']}</td>"
                f"<td>{s['foods']:.2f} [{s['lo']:.2f}, {s['hi']:.2f}]</td>"
                f"<td>{s['median']:.1f}</td><td>{s['max']:.0f}</td>"
                f"<td>{s['win']:.1%}</td><td>{s['dead']:.1%}</td><td>{s['trunc']:.1%}</td>"
                f"<td>{s['spf']:.1f}</td></tr>")
    rows = "".join(row(m, t) for m in ("original", "edited") for t in ("dev", "held"))
    sweep_rows = "".join(
        f"<tr><td>{s['max_steps']}</td><td>{s['foods']:.2f}</td><td>{s['win']:.0%}</td></tr>"
        for s in sweep
    )
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Prompt-B edit vs original</title>
<style>
body {{ font-family: var(--font-sans, system-ui), sans-serif; color: var(--foreground); margin: 0; }}
table {{ border-collapse: collapse; font-size: 13px; margin: 10px 0 18px; }}
th, td {{ border-bottom: 1px solid var(--border); padding: 6px 9px; text-align: right; }}
th:first-child, td:first-child {{ text-align: left; }}
h1 {{ font-size: 19px; }} h2 {{ font-size: 15px; }}
img {{ width: 100%; height: auto; margin: 8px 0 18px; }}
.note {{ font-size: 13px; color: var(--muted); line-height: 1.55; }}
</style></head><body>
<h1>Prompt-B edit vs the original 5x5 model</h1>
<p class="note">Audit: {audit_d['changed']:,} changed scalars ({audit_d['pct']:.4f}%),
keys/shapes/dtypes intact: {audit_d['keys_ok'] and audit_d['shapes_ok'] and audit_d['dtypes_ok']},
patch reproduces the edited file bit-for-bit: {audit_d['patch_ok']},
all old values match: {audit_d['old_ok']}, max |delta| {audit_d['max_delta']:.0f}.</p>
<table>
<tr><th>model</th><th>seeds</th><th>n</th><th>foods [95% CI]</th><th>median</th><th>max</th>
<th>win</th><th>dead</th><th>timeout</th><th>steps/food</th></tr>
{rows}
</table>
<h2>Win rate vs step budget (edited model, held-out)</h2>
<table><tr><th>max_steps</th><th>foods</th><th>win</th></tr>{sweep_rows}</table>
<img src="v3_comparison.png" alt="comparison">
</body></html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def main():
    a = audit()
    print("audit:", a)
    env150 = gym.make("Snake-v0", size=5, max_steps=150)
    orig = load(ORIG, env150)
    edit = load(EDIT, env150)

    results = {}
    for name, net in (("original", orig), ("edited", edit)):
        for tag, seeds in (("dev", DEV), ("held", HELD)):
            rows = evaluate(net, seeds, 150)
            results[(name, tag)] = summarize(rows)
            results[(name, tag + "_rows")] = rows
            s = results[(name, tag)]
            print(f"{name:8s} {tag:4s}: foods {s['foods']:5.2f} [{s['lo']:.2f},{s['hi']:.2f}] "
                  f"median {s['median']:4.1f} max {s['max']:.0f} win {s['win']:.3f} "
                  f"dead {s['dead']:.2f} trunc {s['trunc']:.2f} spf {s['spf']:.1f}")

    sweep = []
    for ms in (150, 200, 250, 300):
        rows = evaluate(edit, HELD, ms)
        s = summarize(rows)
        sweep.append({"max_steps": ms, "foods": s["foods"], "win": s["win"]})
        if ms == 250:
            results[("edited", "held250")] = s
            results[("edited", "held250_rows")] = rows
        print(f"edited max_steps={ms:3d}: foods {s['foods']:.2f} win {s['win']:.0%} dead {s['dead']:.2f}")

    # paired delta on held-out
    b = np.array([r["foods"] for r in results[("original", "held_rows")]], float)
    e = np.array([r["foods"] for r in results[("edited", "held_rows")]], float)
    d = e - b
    lo, hi = boot_ci(d)
    print(f"paired delta (held-out): {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] "
          f"| up {int((d>0).sum())} down {int((d<0).sum())} tie {int((d==0).sum())}")

    with open(os.path.join(HERE, "v3_per_seed.csv"), "w", encoding="utf-8") as f:
        f.write("model,set,seed,foods,win,dead,trunc,steps,return\n")
        for (name, tag) in (("original", "dev"), ("edited", "dev"),
                            ("original", "held"), ("edited", "held")):
            for r in results[(name, tag + "_rows")]:
                f.write(f"{name},{tag},{r['seed']},{r['foods']},{r['win']},{r['dead']},"
                        f"{r['trunc']},{r['steps']},{r['return']:.6f}\n")
    with open(os.path.join(HERE, "v3_summary.csv"), "w", encoding="utf-8") as f:
        f.write("model,set,n,foods,ci_lo,ci_hi,median,max,win,dead,trunc,steps_per_food\n")
        for (name, tag) in (("original", "dev"), ("edited", "dev"),
                            ("original", "held"), ("edited", "held")):
            s = results[(name, tag)]
            f.write(f"{name},{tag},{s['n']},{s['foods']:.4f},{s['lo']:.4f},{s['hi']:.4f},"
                    f"{s['median']:.2f},{s['max']:.0f},{s['win']:.4f},{s['dead']:.4f},"
                    f"{s['trunc']:.4f},{s['spf']:.2f}\n")

    png = os.path.join(HERE, "v3_comparison.png")
    plot(results, sweep, png)
    write_html(results, a, sweep, os.path.join(HERE, "v3_report.html"))
    print("wrote v3_comparison.png, v3_report.html, v3_summary.csv, v3_per_seed.csv")


if __name__ == "__main__":
    main()
