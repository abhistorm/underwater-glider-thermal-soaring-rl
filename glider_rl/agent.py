"""Tabular Q-learning agent with eligibility traces (Watkins' Q(lambda)).

The state space is small (16*2*3*4*3*2*2 = 4608 states, 6 actions), so a
table is exact, fast and fully reproducible. Traces help credit assign the
delayed payoff of e.g. an expensive deep pump reversal that buys a long
favourable-current ride.
"""
from __future__ import annotations

import numpy as np

from .dynamics import ACTIONS
from .environment import GliderEnv, MissionParams


class QLambdaAgent:
    def __init__(self, alpha: float = 0.05, gamma: float = 0.995, lam: float = 0.85,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.02, seed: int = 0):
        self.alpha, self.gamma, self.lam = alpha, gamma, lam
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.rng = np.random.default_rng(seed)
        self.q = np.zeros(GliderEnv.STATE_SHAPE + (len(ACTIONS),), dtype=np.float64)
        self.e = np.zeros_like(self.q)

    def epsilon(self, episode: int, total_episodes: int) -> float:
        frac = min(1.0, episode / max(1, int(0.35 * total_episodes)))
        return self.epsilon_start + frac * (self.epsilon_end - self.epsilon_start)

    def act(self, state: tuple[int, ...], epsilon: float = 0.0) -> int:
        if epsilon > 0 and self.rng.random() < epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        return int(np.argmax(self.q[state]))

    def update(self, state, action, reward, next_state, done, next_action=None):
        """One Watkins Q(lambda) update; returns the TD error."""
        q_sa = self.q[state + (action,)]
        greedy_next = int(np.argmax(self.q[next_state]))
        target = reward if done else reward + self.gamma * self.q[next_state + (greedy_next,)]
        td = target - q_sa
        self.e[state + (action,)] += 1.0
        self.q += self.alpha * td * self.e
        if done or (next_action is not None and next_action != greedy_next):
            self.e[:] = 0.0  # Watkins: cut traces on exploratory action
        else:
            self.e *= self.gamma * self.lam
        return float(td)

    def reset_traces(self):
        self.e[:] = 0.0


def train_agent(episodes: int = 8000, seed: int = 7, log_every: int = 100, **agent_kwargs) -> tuple[QLambdaAgent, list[dict]]:
    """Train across randomised ocean conditions; return agent + training log."""
    agent = QLambdaAgent(seed=seed, **agent_kwargs)
    env = GliderEnv()
    log: list[dict] = []
    returns, successes = [], []
    for ep in range(episodes):
        # Battery curriculum: start with a generous battery so the agent
        # experiences completed missions, anneal to the real 24 kJ budget
        # by 50% of training. Evaluation always uses the real budget.
        frac = min(1.0, ep / max(1, int(0.5 * episodes)))
        env.mission = MissionParams(battery_j=32_000.0 - frac * 8_000.0)
        state = env.reset(seed=10_000 + ep)
        agent.reset_traces()
        eps = agent.epsilon(ep, episodes)
        # Late-training step-size decay for a stable final policy.
        late = max(0.0, (ep / episodes - 0.7) / 0.3)
        agent.alpha = agent_kwargs.get("alpha", 0.05) * (1.0 - 0.6 * min(1.0, late))
        action = agent.act(state, eps)
        total = 0.0
        while not env.done:
            next_state, reward, done, _ = env.step(action)
            total += reward
            next_action = None if done else agent.act(next_state, eps)
            agent.update(state, action, reward, next_state, done, next_action)
            state, action = next_state, next_action
        returns.append(total)
        successes.append(1.0 if env.success else 0.0)
        if (ep + 1) % log_every == 0 or ep == 0:
            window = returns[-log_every:]
            log.append({
                "episode": ep + 1,
                "mean_return_last_100": float(np.mean(window)),
                "success_rate_last_100": float(np.mean(successes[-log_every:])),
                "epsilon": float(eps),
            })
    return agent, log
