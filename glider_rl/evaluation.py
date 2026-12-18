"""Held-out evaluation: every controller faces identical ocean conditions."""
from __future__ import annotations

import numpy as np

from .agent import QLambdaAgent
from .baselines import FixedSawtoothController, GreedyDepthController
from .environment import GliderEnv
from .ocean import sample_ocean

# Held-out seeds are disjoint from training seeds (10_000+episode).
HELD_OUT_SEED_BASE = 900_000


def run_episode(controller: str, ocean_params, agent: QLambdaAgent | None = None) -> tuple[dict, GliderEnv]:
    env = GliderEnv()
    env.reset(ocean_params=ocean_params)
    if controller == "rl_agent":
        assert agent is not None
        while not env.done:
            env.step(agent.act(env.state(), epsilon=0.0))
    elif controller in ("fixed_sawtooth", "greedy_depth"):
        ctrl = FixedSawtoothController() if controller == "fixed_sawtooth" else GreedyDepthController()
        while not env.done:
            env.step(ctrl.act(env))
    else:
        raise ValueError(f"unknown controller {controller!r}")
    return env.metrics(), env


def evaluate(agent: QLambdaAgent, n_conditions: int = 60, seed_base: int = HELD_OUT_SEED_BASE) -> dict:
    controllers = ["rl_agent", "fixed_sawtooth", "greedy_depth"]
    per_controller: dict[str, list[dict]] = {c: [] for c in controllers}
    conditions = []
    for i in range(n_conditions):
        rng = np.random.default_rng(seed_base + i)
        params = sample_ocean(rng)
        conditions.append(params)
        for c in controllers:
            metrics, _ = run_episode(c, params, agent)
            metrics["condition"] = i
            metrics["surface_current_ms"] = params.surface_current_ms
            metrics["jet_strength_ms"] = params.jet_strength_ms
            per_controller[c].append(metrics)

    summary = {}
    for c, rows in per_controller.items():
        def mean(key):
            vals = [r[key] for r in rows if np.isfinite(r[key])]
            return float(np.mean(vals)) if vals else float("nan")
        summary[c] = {
            "n_conditions": n_conditions,
            "success_rate": mean("success"),
            "mean_distance_km": mean("distance_km"),
            "mean_energy_per_km_kj": mean("energy_per_km_kj"),
            "mean_energy_used_kj": mean("energy_used_kj"),
            "mean_battery_remaining_pct": mean("battery_remaining_pct"),
            "mean_ground_speed_ms": mean("mean_ground_speed_ms"),
            "mean_duration_h": mean("duration_h"),
            "mean_surfacings": mean("surfacings"),
        }
    return {"summary": summary, "episodes": per_controller, "conditions": conditions}
