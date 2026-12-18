"""Minimalny projekt RL: Pacman (Atari / ALE) w Gymnasium.

Dwa algorytmy roznych klas:
  * dqn - value-based, off-policy (Double DQN + replay buffer + target network)
  * a2c - policy-gradient, on-policy (actor-critic z GAE)

Uzycie:
  uv sync
  uv run python train.py --algo dqn
  uv run python train.py --algo a2c --steps 500000
  uv run python train.py --play runs/dqn.pt
"""

import argparse
import random
import time
from collections import deque
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium.wrappers import FrameStackObservation

ENV_ID = "ALE/Pacman-v5"
STACK = 4  # liczba kolejnych klatek RAM w stanie (4 x 128 = 512 cech)
gym.register_envs(ale_py)


# ---------------------------------------------------------------------------
# Srodowisko i pomocnicze funkcje
# ---------------------------------------------------------------------------
def make_env(render_mode=None):
    """ALE/Pacman-v5 z obserwacja RAM (128 B) i stosem 4 klatek."""
    env = gym.make(ENV_ID, obs_type="ram", render_mode=render_mode)
    return FrameStackObservation(env, stack_size=STACK)


def as_tensor(obs, device):
    """uint8 (4, 128) -> float32 (512,) w zakresie [0, 1]."""
    return torch.as_tensor(np.asarray(obs), dtype=torch.float32, device=device).div_(255.0).flatten()


def build_model(algo, obs_dim, n_actions, hidden):
    if algo == "dqn":
        return MLP(obs_dim, n_actions, hidden)
    return ActorCritic(obs_dim, n_actions, hidden)


def greedy_action(model, algo, obs, device):
    with torch.no_grad():
        out = model(as_tensor(obs, device).unsqueeze(0))
        logits = out[0] if algo == "a2c" else out
        return int(logits.argmax(dim=1).item())


def evaluate(env, model, algo, device, episodes, seed):
    """Greedy (deterministyczna) ocena na surowym wyniku gry."""
    model.eval()
    scores, lengths = [], []
    for i in range(episodes):
        obs, _ = env.reset(seed=seed + i)
        score, length, done = 0.0, 0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(greedy_action(model, algo, obs, device))
            score += float(reward)
            length += 1
            done = terminated or truncated
        scores.append(score)
        lengths.append(length)
    model.train()
    print(
        f"[EVAL {algo.upper()}] {episodes} ep | score mean {np.mean(scores):.1f} +/- {np.std(scores):.1f}"
        f" | min {min(scores):.0f} | max {max(scores):.0f} | len {np.mean(lengths):.0f}",
        flush=True,
    )
    return scores


# ---------------------------------------------------------------------------
# Sieci neuronowe
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Q-network dla DQN: 512 -> hidden -> hidden -> 5 wartosci akcji."""

    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ActorCritic(nn.Module):
    """Wspolny trunk + glowa aktora (logity) i krytyka (V(s))."""

    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.actor(h), self.critic(h).squeeze(-1)


# ---------------------------------------------------------------------------
# DQN: value-based, off-policy
# ---------------------------------------------------------------------------
class ReplayBuffer:
    """Bufor doswiadczen w uint8 (oszczedny pamieciowo)."""

    def __init__(self, capacity, obs_shape, rng):
        self.capacity, self.rng = capacity, rng
        self.obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.next_obs = np.zeros((capacity, *obs_shape), dtype=np.uint8)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos, self.size = 0, 0

    def add(self, obs, action, reward, next_obs, done):
        i = self.pos
        self.obs[i], self.next_obs[i] = obs, next_obs
        self.actions[i], self.rewards[i], self.dones[i] = action, reward, float(done)
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device):
        idx = self.rng.integers(0, self.size, size=batch_size)

        def states(arr):
            return torch.as_tensor(arr[idx].reshape(batch_size, -1), dtype=torch.float32, device=device).div_(255.0)

        return (
            states(self.obs),
            torch.as_tensor(self.actions[idx], dtype=torch.int64, device=device),
            torch.as_tensor(self.rewards[idx], dtype=torch.float32, device=device),
            torch.as_tensor(self.dones[idx], dtype=torch.float32, device=device),
            states(self.next_obs),
        )


def train_dqn(args, device, steps):
    env, eval_env = make_env(), make_env()
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    q = build_model("dqn", int(np.prod(obs_shape)), n_actions, args.hidden).to(device)
    target = build_model("dqn", int(np.prod(obs_shape)), n_actions, args.hidden).to(device)
    target.load_state_dict(q.state_dict())
    target.eval()

    lr = args.lr or 5e-4
    optimizer = torch.optim.Adam(q.parameters(), lr=lr)
    rng = np.random.default_rng(args.seed)
    buffer = ReplayBuffer(args.buffer, obs_shape, np.random.default_rng(args.seed + 1))

    obs, _ = env.reset(seed=args.seed)
    ep_return = ep_length = 0
    returns, lengths, losses = deque(maxlen=50), deque(maxlen=50), deque(maxlen=1000)
    updates, t0, next_log = 0, time.time(), args.log_every
    print(f"[DQN] env={ENV_ID} obs={obs_shape} steps={steps} device={device} lr={lr}", flush=True)

    for step in range(1, steps + 1):
        # liniowy anneal epsilon: eksploracja -> eksploatacja
        frac = max(0.0, 1.0 - step / args.eps_decay)
        eps = args.eps_end + (args.eps_start - args.eps_end) * frac
        if rng.random() < eps:
            action = int(rng.integers(n_actions))
        else:
            action = greedy_action(q, "dqn", obs, device)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        # standaryzowane w DQN-ie Atari obcinanie nagrody do {-1, 0, 1}; ocena uzywa surowego wyniku
        buffer.add(obs, action, float(np.clip(reward, -1.0, 1.0)), next_obs, terminated)
        ep_return += float(reward)
        ep_length += 1
        obs = next_obs

        if terminated or truncated:
            returns.append(ep_return)
            lengths.append(ep_length)
            ep_return, ep_length = 0, 0
            obs, _ = env.reset()

        if step >= args.warmup and buffer.size >= args.batch:
            s, a, r, d, ns = buffer.sample(args.batch, device)
            with torch.no_grad():
                # Double DQN: akcje wybiera siec online, wartosc liczy siec target
                next_actions = q(ns).argmax(dim=1, keepdim=True)
                next_q = target(ns).gather(1, next_actions).squeeze(1)
                td_target = r + args.gamma * (1.0 - d) * next_q
            q_values = q(s).gather(1, a.unsqueeze(1)).squeeze(1)
            loss = F.smooth_l1_loss(q_values, td_target)

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            optimizer.step()
            losses.append(loss.item())
            updates += 1
            if updates % args.target_update == 0:
                target.load_state_dict(q.state_dict())

        if step >= next_log:
            elapsed = time.time() - t0
            avg_ret = float(np.mean(returns)) if returns else float("nan")
            avg_len = float(np.mean(lengths)) if lengths else 0.0
            avg_loss = float(np.mean(losses)) if losses else 0.0
            print(
                f"[DQN] step {step:>8}/{steps} | eps {eps:.3f} | return(50) {avg_ret:7.1f}"
                f" | len {avg_len:6.1f} | loss {avg_loss:.4f} | {step / elapsed:5.0f} steps/s",
                flush=True,
            )
            next_log += args.log_every

    evaluate(eval_env, q, "dqn", device, args.eval_episodes, args.seed + 100_000)
    env.close()
    eval_env.close()
    return q, obs_shape


# ---------------------------------------------------------------------------
# A2C: policy-gradient, on-policy (actor-critic z GAE)
# ---------------------------------------------------------------------------
def train_a2c(args, device, steps):
    env, eval_env = make_env(), make_env()
    obs_shape = env.observation_space.shape
    n_actions = env.action_space.n

    model = build_model("a2c", int(np.prod(obs_shape)), n_actions, args.hidden).to(device)
    lr = args.lr or 7e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    rollout = args.rollout
    total_updates = max(1, steps // rollout)
    obs, _ = env.reset(seed=args.seed)
    ep_return = ep_length = 0
    returns, lengths, losses = deque(maxlen=50), deque(maxlen=50), deque(maxlen=100)
    pi_losses, v_losses, entropies = deque(maxlen=100), deque(maxlen=100), deque(maxlen=100)
    step, t0, next_log = 0, time.time(), args.log_every
    print(f"[A2C] env={ENV_ID} obs={obs_shape} steps={total_updates * rollout} device={device} lr={lr}", flush=True)

    for _ in range(total_updates):
        log_probs, values, rewards, dones, ents = [], [], [], [], []

        # 1) Zbierz rollout (stala liczba krokow, takze przez granice epizodow)
        for _ in range(rollout):
            logits, value = model(as_tensor(obs, device).unsqueeze(0))
            dist = torch.distributions.Categorical(logits=logits)
            action = dist.sample()
            next_obs, reward, terminated, truncated, _ = env.step(int(action.item()))

            log_probs.append(dist.log_prob(action).squeeze(0))
            ents.append(dist.entropy().squeeze(0))
            values.append(value.squeeze(0))
            rewards.append(float(np.clip(reward, -1.0, 1.0)))
            dones.append(float(terminated))
            step += 1

            ep_return += float(reward)
            ep_length += 1
            obs = next_obs
            if terminated or truncated:
                returns.append(ep_return)
                lengths.append(ep_length)
                ep_return, ep_length = 0, 0
                obs, _ = env.reset()

        # 2) GAE(lam): przewagi z bootstrapem V(last_obs) na koncu rolloutu
        with torch.no_grad():
            _, last_value = model(as_tensor(next_obs, device).unsqueeze(0))
            last_value = last_value.squeeze(0)
            values_detached = torch.stack(values).detach()
            advantages = torch.zeros(rollout, device=device)
            gae = torch.zeros((), device=device)
            for t in reversed(range(rollout)):
                next_value = last_value if t == rollout - 1 else values_detached[t + 1]
                mask = 1.0 - dones[t]
                delta = rewards[t] + args.gamma * next_value * mask - values_detached[t]
                gae = delta + args.gamma * args.gae_lambda * mask * gae
                advantages[t] = gae
            value_targets = advantages + values_detached
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        # 3) Strata aktora (policy gradient) + krytyka (MSE) - entropia (eksploracja)
        policy_loss = -(torch.stack(log_probs) * advantages).mean()
        value_loss = F.mse_loss(torch.stack(values), value_targets)
        entropy = torch.stack(ents).mean()
        loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy

        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step()

        losses.append(loss.item())
        pi_losses.append(policy_loss.item())
        v_losses.append(value_loss.item())
        entropies.append(entropy.item())

        if step >= next_log:
            elapsed = time.time() - t0
            avg_ret = float(np.mean(returns)) if returns else float("nan")
            avg_len = float(np.mean(lengths)) if lengths else 0.0
            print(
                f"[A2C] step {step:>8}/{total_updates * rollout} | return(50) {avg_ret:7.1f}"
                f" | len {avg_len:6.1f} | loss {np.mean(losses):.4f}"
                f" (pi {np.mean(pi_losses):.3f}, v {np.mean(v_losses):.3f})"
                f" | ent {np.mean(entropies):.3f} | {step / elapsed:5.0f} steps/s",
                flush=True,
            )
            next_log += args.log_every

    evaluate(eval_env, model, "a2c", device, args.eval_episodes, args.seed + 100_000)
    env.close()
    eval_env.close()
    return model, obs_shape


# ---------------------------------------------------------------------------
# Zapis / odtwarzanie modelu i CLI
# ---------------------------------------------------------------------------
def save_checkpoint(path, algo, model, hidden, obs_shape, steps, seed):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "algo": algo,
            "hidden": int(hidden),
            "obs_shape": [int(d) for d in obs_shape],
            "state_dict": model.state_dict(),
            "steps": int(steps),
            "seed": int(seed),
        },
        path,
    )


def play(args, device):
    """Wczytaj checkpoint i zagraj greedy z renderowaniem (okno ALE)."""
    ckpt = torch.load(args.play, map_location=device, weights_only=True)
    algo = ckpt["algo"]
    obs_shape = tuple(ckpt["obs_shape"])
    env = make_env(render_mode="human")
    model = build_model(algo, int(np.prod(obs_shape)), env.action_space.n, int(ckpt["hidden"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"[PLAY] {algo.upper()} z {args.play} | {args.episodes} epizod(y)", flush=True)

    for i in range(args.episodes):
        obs, _ = env.reset(seed=args.seed + i)
        score, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(greedy_action(model, algo, obs, device))
            score += float(reward)
            done = terminated or truncated
        print(f"[PLAY] epizod {i + 1}/{args.episodes}: score {score:.0f}", flush=True)
    env.close()


def parse_args():
    p = argparse.ArgumentParser(description="Pacman RL: DQN (value-based) i A2C (policy-gradient) w Gymnasium/ALE.")
    p.add_argument("--algo", choices=["dqn", "a2c"], default="dqn", help="algorytm treningu")
    p.add_argument("--steps", type=int, default=None, help="liczba krokow srodowiska (domyslnie: DQN 300000, A2C 500000)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=128, help="szerokosc warstw ukrytych")
    p.add_argument("--lr", type=float, default=None, help="learning rate (domyslnie: DQN 5e-4, A2C 7e-4)")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--device", default=None, help="cpu / cuda (domyslnie auto)")
    p.add_argument("--save", default=None, help="sciezka checkpointu (domyslnie runs/<algo>.pt)")
    p.add_argument("--eval-episodes", type=int, default=10, help="liczba epizodow oceny po treningu")
    p.add_argument("--log-every", type=int, default=10_000, help="co ile krokow wypisac log")

    g = p.add_argument_group("DQN")
    g.add_argument("--buffer", type=int, default=100_000, help="pojemnosc replay buffer")
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--warmup", type=int, default=5_000, help="kroki losowe przed pierwsza aktualizacja")
    g.add_argument("--target-update", type=int, default=1_000, help="co ile aktualizacji kopiowac siec target")
    g.add_argument("--eps-start", type=float, default=1.0)
    g.add_argument("--eps-end", type=float, default=0.05)
    g.add_argument("--eps-decay", type=int, default=150_000, help="liczba krokow liniowego spadku epsilon")

    g = p.add_argument_group("A2C")
    g.add_argument("--rollout", type=int, default=32, help="dlugosc rolloutu na aktualizacje")
    g.add_argument("--gae-lambda", type=float, default=0.95)
    g.add_argument("--value-coef", type=float, default=0.5, help="waga straty krytyka")
    g.add_argument("--entropy-coef", type=float, default=0.01, help="waga entropii (eksploracja)")

    g = p.add_argument_group("Play")
    g.add_argument("--play", metavar="CHECKPOINT", default=None, help="zamiast treningu: wczytaj model i renderuj gre")
    g.add_argument("--episodes", type=int, default=3, help="liczba epizodow w trybie --play")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.play:
        play(args, device)
        return

    steps = args.steps if args.steps is not None else (300_000 if args.algo == "dqn" else 500_000)
    trainer = train_dqn if args.algo == "dqn" else train_a2c
    model, obs_shape = trainer(args, device, steps)

    path = Path(args.save) if args.save else Path("runs") / f"{args.algo}.pt"
    save_checkpoint(path, args.algo, model, args.hidden, obs_shape, steps, args.seed)
    print(f"[SAVE] {args.algo.upper()} -> {path}", flush=True)


if __name__ == "__main__":
    main()
