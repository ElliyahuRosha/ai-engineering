import gymnasium as gym
import yaml, random, torch, copy, math, matplotlib
import numpy as np
import os, sys, time
from collections import deque
import snake_env
from torch import nn
import torch.nn.functional as F
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

class ReplayBuffer:
	def __init__(self, capacity):
		self.capacity = capacity
		self.buffer = deque(maxlen=capacity)
	def __len__(self):
		return len(self.buffer)
	def push(self, item):
		self.buffer.append(item)
	def sample(self, batch_size):
		return random.sample(self.buffer, batch_size)

class QNetwork(nn.Module):
	def __init__(self, obs_shape, action_dim):
		super().__init__()
		self.output_dim = action_dim
		channels, height, width = obs_shape
		self.conv1 = nn.Conv2d(channels, 32, 3, padding=1)
		self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
		self.fc1 = nn.Linear(64 * height * width, 256)
		self.fc2 = nn.Linear(256, self.output_dim)
	def forward(self, x):
		x = F.relu(self.conv1(x))
		x = F.relu(self.conv2(x))
		x = x.flatten(1)
		return self.fc2(F.relu(self.fc1(x)))

def epsilon_by_step(t, cfg):
	start = cfg['eps_start']
	end = cfg['eps_end']
	decay = cfg['eps_decay']
	return end + (start - end) * math.exp(-t/decay)

def q_values(net, state):
	state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
	with torch.no_grad():
		return net(state)

def select_action(net, state, epsilon, action_space):
	if random.random() < epsilon:
		return action_space.sample()
	return q_values(net, state).argmax(dim=1).item()

def batch_to_tensors(batch):
	states, actions, rewards, next_states, dones = zip(*batch)

	states      = torch.tensor(np.array(states, dtype=np.float32), dtype=torch.float32)
	actions     = torch.tensor(np.array(actions, dtype=np.int64), dtype=torch.int64)
	rewards     = torch.tensor(np.array(rewards, dtype=np.float32), dtype=torch.float32)
	next_states = torch.tensor(np.array(next_states, dtype=np.float32), dtype=torch.float32)
	dones       = torch.tensor(np.array(dones, dtype=np.float32), dtype=torch.float32)
	return states, actions, rewards, next_states, dones

def soft_update(target_net, online_net, tau):
    with torch.no_grad():
        for target_param, online_param in zip(target_net.parameters(), online_net.parameters()):
            target_param.data.copy_((1.0 - tau) * target_param.data + tau * online_param.data)

LOSS_FN = nn.MSELoss()

def optimize_model(online_net, target_net, optimizer, replay, cfg):
	states, actions, rewards, next_states, dones = batch_to_tensors(replay.sample(cfg['batch_size']))

	q_all = online_net(states)

	predictions = q_all.gather(1, actions.unsqueeze(1)).squeeze(1)
	with torch.no_grad():
		next_q_all = target_net(next_states)
		max_next_q = next_q_all.max(dim=1)[0]

	targets = rewards + (1-dones) * cfg['gamma'] * max_next_q

	loss = LOSS_FN(predictions, targets)

	loss_value = loss.item()

	optimizer.zero_grad()
	loss.backward()

	optimizer.step()

	soft_update(target_net, online_net, cfg["tau"])
	return loss_value

def evaluate(net, eval_env, eval_seeds, n_episodes):
	scores = []
	foods = []
	lengths = []
	steps = []
	wins = []
	deads = []
	gaps = []
	for i in range(n_episodes):
		state, info = eval_env.reset(seed=eval_seeds[i])
		done = False
		total_reward = 0
		ep_steps = 0

		while not done:
			q = q_values(net, state)
			action = int(q.argmax(dim=1).item())
			gaps.append(float(q.max(dim=1).values.item() - q.min(dim=1).values.item()))

			state, reward, terminated, truncated, info = eval_env.step(action)
			done = terminated or truncated
			total_reward += reward
			ep_steps += 1

		scores.append(total_reward)
		foods.append(info['foods'])
		lengths.append(info['length'])
		steps.append(ep_steps)
		wins.append(float(info['win']))
		deads.append(float(info['dead']))

	scores = np.array(scores, dtype=np.float32)
	return {
		'mean':       float(scores.mean()),
		'median':     float(np.median(scores)),
		'std':        float(scores.std()),
		'foods':      float(np.mean(foods)),
		'length':     float(np.mean(lengths)),
		'steps_food': float(np.sum(steps) / max(np.sum(foods), 1)),
		'win':        float(np.mean(wins)),
		'dead':       float(np.mean(deads)),
		'gap':        float(np.mean(gaps)),
		'n':          n_episodes,
	}

def fmt_eval(stats):
	return (f"mean {stats['mean']:6.1f} | median {stats['median']:6.1f} | "
	        f"std {stats['std']:5.1f} | foods {stats['foods']:4.1f} | "
	        f"len {stats['length']:4.1f} | steps/food {stats['steps_food']:5.1f} | "
	        f"win {stats['win']:.2f} | dead {stats['dead']:.2f} | "
	        f"gap {stats['gap']:5.2f} | n={stats['n']}")

def save_diagnostics(tag, cfg, h):
    returns          = h["returns"]
    foods            = h["foods"]
    lengths          = h["length"]
    loss_history     = h["loss"]
    q_mean_history   = h["q_mean"]
    eval_episodes_at = h["eval_at"]
    eval_history     = h["eval_mean"]
    eval_foods       = h["eval_foods"]
    eval_length      = h["eval_length"]
    eval_steps_food  = h["eval_steps_food"]
    eval_gap         = h["eval_gap"]

    window = min(20, len(returns))
    moving = np.convolve(returns, np.ones(window) / window, mode="valid")
    foods_ma = np.convolve(foods, np.ones(window) / window, mode="valid")
    loss_arr = np.array(loss_history)
    if len(loss_arr) == 0:
        loss_arr = np.zeros(1)
    loss_window = min(200, len(loss_arr))
    loss_roll = np.convolve(loss_arr, np.ones(loss_window) / loss_window, mode="valid")

    fig, axes = plt.subplots(4, 1, figsize=(9.5, 13), sharex=False)

    ax = axes[0]
    ax.plot(returns, color="#9aa5b1", linewidth=0.8, alpha=0.7, label="episode return")
    ax.plot(range(window - 1, len(returns)), moving, color="#c0392b", linewidth=1.8,
            label=f"moving average ({window})")
    if eval_history:
        ax.plot(eval_episodes_at, eval_history, color="#1f7a3f", marker="o", markersize=3,
                linewidth=1.2, label="evaluate (greedy, fixed seeds)")
    ax.set_ylabel("return")
    ax.legend(loc="upper left")

    ax = axes[1]
    ax.plot(foods, color="#2c6e8f", linewidth=0.7, alpha=0.30)
    ax.plot(range(window - 1, len(foods)), foods_ma, color="#2c6e8f", linewidth=1.8,
            label=f"foods MA ({window})")
    if eval_foods:
        ax.plot(eval_episodes_at, eval_foods, color="#1f7a3f", marker="o", markersize=3,
                linewidth=1.2, label="eval foods")
    ax.set_ylabel("foods per episode")
    ax.legend(loc="upper left")

    ax2 = ax.twinx()
    ax2.plot(lengths, color="#8e44ad", linewidth=0.7, alpha=0.25)
    if eval_length:
        ax2.plot(eval_episodes_at, eval_length, color="#8e44ad", linestyle="--",
                 marker=".", markersize=3, linewidth=1.1, label="eval length")
    ax2.set_ylabel("length", color="#8e44ad")
    ax2.tick_params(axis="y", labelcolor="#8e44ad")

    ax = axes[2]
    ax.plot(q_mean_history, color="#2c6e8f", linewidth=1.0)
    ax.set_ylabel("mean |Q| on 256 fixed states")
    ax.set_xlabel("episode")
    ax2 = ax.twinx()
    if eval_gap:
        ax2.plot(eval_episodes_at, eval_gap, color="#d97706", linestyle="--",
                 marker=".", markersize=3, linewidth=1.0,
                 label="eval mean max-min Q")
    ax2.set_ylabel("eval mean max-min Q", color="#d97706")
    ax2.tick_params(axis="y", labelcolor="#d97706")

    ax = axes[3]
    ax.plot(loss_roll, color="#8a5a2b", linewidth=1.4)
    ax.set_ylabel("loss (rolling mean 200 updates)")
    ax.set_xlabel("update step")

    for ax in axes:
        ax.grid(alpha=0.25)

    fig.suptitle(f"{tag} | batch={cfg['batch_size']} | tau={cfg['tau']} | "
                 f"eps_decay={cfg['eps_decay']} | episodes={cfg['num_episodes']}", fontsize=10)
    fig.tight_layout()

    os.makedirs("runs", exist_ok=True)
    out = f"runs/diagnostics_{tag}_seed{cfg['seed']}.png"
    fig.savefig(out, dpi=140)

    np.savetxt(f"runs/returns_{tag}_seed{cfg['seed']}.csv", np.array(returns), delimiter=",", fmt="%.1f")
    np.savetxt(f"runs/eval_{tag}_seed{cfg['seed']}.csv",
               np.array([eval_episodes_at, eval_history, eval_foods, eval_length,
                         eval_steps_food, eval_gap]).T,
               delimiter=",", fmt="%g",
               header="episode,return,foods,length,steps_per_food,gap", comments="")
    print(f"saved: {out}")
    print(f"mean  first 20: {np.mean(returns[:20]):.1f} | last 50: {np.mean(returns[-50:]):.1f}")

    last100 = np.array(returns[-100:])
    cross = next((i for i, v in enumerate(foods_ma) if v >= 1.0), None)
    print(f"foods MA20 first >= 1.0 at episode: {cross}")
    print(f"last-100: return {last100.mean():.1f} +/- {last100.std():.1f} | "
          f"foods {np.mean(foods[-100:]):.2f} | length {np.mean(lengths[-100:]):.2f}")
    print(f"|Q| first -> last: {q_mean_history[0]:.2f} -> {q_mean_history[-1]:.2f}")
    print(f"|Q| max: {max(q_mean_history):.2f} at episode {int(np.argmax(q_mean_history))}")
    print(f"loss max: {loss_arr.max():.2f} | loss last 500 mean: {loss_arr[-500:].mean():.2f}")

def train(cfg, tag, history):
	print(f"run tag: {tag}")

	os.makedirs("runs", exist_ok=True)

	# Snapshot the exact config next to the artifacts, so every run is reproducible.
	with open(f"runs/config_{tag}_seed{cfg['seed']}.yml", "w") as f:
		yaml.safe_dump(cfg, f, sort_keys=False)

	random.seed(cfg["seed"])
	np.random.seed(cfg["seed"])
	torch.manual_seed(cfg["seed"])

	env = gym.make(cfg["env_id"], size=cfg.get("size", 4), max_steps=cfg.get("max_steps", 100))
	env.action_space.seed(cfg["seed"])
	env.observation_space.seed(cfg["seed"])
	state, info = env.reset(seed=cfg["seed"])

	eval_env = gym.make(cfg["env_id"], size=cfg.get("size", 4), max_steps=cfg.get("max_steps", 100))
	eval_env.action_space.seed(cfg["seed"])
	eval_env.observation_space.seed(cfg["seed"])
	eval_seeds = [cfg["seed"] * 1000 + i for i in range(50)]

	demo_env = gym.make(cfg["env_id"], render_mode="human",
	                    size=cfg.get("size", 4), max_steps=cfg.get("max_steps", 100))
	demo_env.action_space.seed(cfg["seed"])

	obs_shape = env.observation_space.shape
	action_dim = env.action_space.n

	online_net = QNetwork(obs_shape, action_dim)

	init_from = cfg.get("init_from")
	if init_from:
		state = torch.load(init_from, map_location="cpu")
		try:
			online_net.load_state_dict(state, strict=True)
			print(f"init from {init_from}: full load ({len(state)} tensors)")
		except RuntimeError:
			conv = {k: v for k, v in state.items() if k.startswith(("conv1.", "conv2."))}
			missing, unexpected = online_net.load_state_dict(conv, strict=False)
			assert not unexpected, unexpected
			assert len(conv) == 4, f"expected 4 conv tensors, got {len(conv)}: {sorted(conv)}"
			print(f"init from {init_from}: transferred {len(conv)} conv tensors, "
			      f"{len(missing)} tensors fresh")

	target_net = copy.deepcopy(online_net)

	optimizer = torch.optim.Adam(online_net.parameters(), lr=cfg['lr'])

	replay = ReplayBuffer(cfg["capacity"])

	loss_history = []
	q_mean_history = []
	returns = []
	foods = []
	lengths = []
	wins = []

	render_ok = cfg['human_render_every'] > 0

	def draw(hold=1.0):
		nonlocal render_ok
		if not render_ok:
			return
		try:
			demo_env.render()
			time.sleep(hold / demo_env.unwrapped.metadata["render_fps"])
		except SystemExit:
			render_ok = False
			demo_env.close()
			print("window closed: human rendering disabled for the rest of the run")

	def show_episode(seed):
		state, info = demo_env.reset(seed=seed)
		done = False

		if render_ok:
			draw()

		while not done:
			with torch.no_grad():
				action = int(q_values(online_net, state).argmax(dim=1).item())
			state, reward, terminated, truncated, info = demo_env.step(action)
			done = terminated or truncated
			if render_ok and not done:
				draw()

		if render_ok:
			draw(hold=2.0)
			demo_env.close()

	def play_episode(epsilon):
		state, info = env.reset()
		done = False
		total_reward = 0
		steps = 0

		while not done:
			action = select_action(online_net, state, epsilon, env.action_space)
			steps += 1

			next_state, reward, terminated, truncated, info = env.step(action)
			done = terminated or truncated

			replay.push((state, action, reward, next_state, terminated))
			if len(replay.buffer) >= max(cfg['batch_size'], cfg.get('learning_starts', 0)):
				loss_history.append(
					optimize_model(online_net, target_net, optimizer, replay, cfg))

			state = next_state
			total_reward += reward

		return steps, total_reward, info['foods'], info['length'], info['win']

	eval_n = cfg['eval_episodes']
	print(f"before training | {fmt_eval(evaluate(online_net, eval_env, eval_seeds, eval_n))}")

	total_steps = 0
	diag_states = []
	env.reset()
	while len(diag_states) < 256:
		_s, _r, _term, _trunc, _ = env.step(env.action_space.sample())
		diag_states.append(_s)
		if _term or _trunc:
			env.reset()
	diag_states = torch.tensor(np.array(diag_states, dtype=np.float32))

	eval_history = []
	eval_episodes_at = []
	eval_foods = []
	eval_length = []
	eval_steps_food = []
	eval_gap = []
	best_score = float("-inf")
	best_episode = -1
	checks_since_improve = 0
	best_path = f"runs/best_{tag}_seed{cfg['seed']}.pt"

	demo_seed_at = 0
	for episode in range(cfg['num_episodes']):
		epsilon = epsilon_by_step(total_steps, cfg)
		steps, total_reward, ep_foods, ep_length, ep_win = play_episode(epsilon)
		if render_ok and (episode + 1) % cfg['human_render_every'] == 0:
			seed = eval_seeds[demo_seed_at % len(eval_seeds)]
			print(f"  [watch] episode {episode:4d} | greedy demo, seed {seed}")
			show_episode(seed)
			demo_seed_at += 1
		total_steps += steps
		returns.append(total_reward)
		foods.append(ep_foods)
		lengths.append(ep_length)
		wins.append(ep_win)
		with torch.no_grad():
			q_mean_history.append(online_net(diag_states).abs().mean().item())

		if (episode + 1) % cfg['eval_every'] == 0:
			stats = evaluate(online_net, eval_env, eval_seeds, eval_n)
			score = stats['mean']
			eval_history.append(score)
			eval_episodes_at.append(episode)
			eval_foods.append(stats['foods'])
			eval_length.append(stats['length'])
			eval_steps_food.append(stats['steps_food'])
			eval_gap.append(stats['gap'])
			improved = score > best_score
			if improved:
				best_score = score
				best_episode = episode
				checks_since_improve = 0
				torch.save(online_net.state_dict(), best_path)
			else:
				checks_since_improve += 1
			print(f"  [eval] episode {episode:4d} | {fmt_eval(stats)} | "
			      f"best {best_score:6.1f} @ {best_episode} | no-improve {checks_since_improve}")

			if cfg['early_stop_patience'] and checks_since_improve >= cfg['early_stop_patience']:
				print(f"early stop at episode {episode}")
				break

		if episode % 100 == 0:
			print(f"episode: {episode}  |  total steps: {total_steps}  |  epsilon: {epsilon:.3f}, total reward: {total_reward}")

	model_path = f"runs/model_{tag}_seed{cfg['seed']}.pt"
	torch.save(online_net.state_dict(), model_path)
	print(f"model saved: {model_path}")

	print(f"last weights      | {fmt_eval(evaluate(online_net, eval_env, eval_seeds, eval_n))}")

	online_net.load_state_dict(torch.load(best_path))
	print(f"best checkpoint: episode {best_episode} | score at save {best_score:.1f}")
	print(f"best checkpoint   | {fmt_eval(evaluate(online_net, eval_env, eval_seeds, eval_n))}")
	print(f"last 50: return {sum(returns[-50:]) / 50:.2f} | "
	      f"foods {np.mean(foods[-50:]):.2f} | length {np.mean(lengths[-50:]):.2f}")

	env.close()
	demo_env.close()

	history["returns"]   = returns
	history["foods"]     = foods
	history["length"]    = lengths
	history["win"]       = wins
	history["loss"]      = loss_history
	history["q_mean"]    = q_mean_history
	history["eval_at"]   = eval_episodes_at
	history["eval_mean"] = eval_history
	history["eval_foods"]      = eval_foods
	history["eval_length"]     = eval_length
	history["eval_steps_food"] = eval_steps_food
	history["eval_gap"]        = eval_gap

def main():
	os.chdir(HERE)
	sys.stdout.reconfigure(line_buffering=True)
	with open("config.yml", 'r') as f:
		cfg = yaml.safe_load(f)
	tag = sys.argv[1] if len(sys.argv) > 1 else cfg.get("tag", f"{cfg.get('size', 4)}x{cfg.get('size', 4)}")

	history = {}
	train(cfg, tag, history)
	save_diagnostics(tag, cfg, history)

if __name__ == "__main__":
	main()
