#!/usr/bin/env python3
"""Train the Q(λ) glider agent and evaluate it against both baselines.

Writes results/results.json and three figures in docs/images/, all from the
actual run. Deterministic: fixed seeds throughout.

Usage:  python3 run_experiment.py [--episodes 8000] [--conditions 60]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from glider_rl.agent import train_agent
from glider_rl.evaluation import evaluate, run_episode
from glider_rl.ocean import Ocean
from glider_rl.plotting import plot_comparison, plot_training_and_conditions, plot_trajectories

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=8000)
    ap.add_argument("--conditions", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    t0 = time.time()
    print(f"Training Q(lambda) agent for {args.episodes} episodes on randomised oceans...")
    agent, training_log = train_agent(episodes=args.episodes, seed=args.seed)
    for row in training_log:
        print(f"  ep {row['episode']:5d}  return {row['mean_return_last_100']:8.2f}  "
              f"success {row['success_rate_last_100']:.2f}  eps {row['epsilon']:.3f}")

    print(f"Evaluating on {args.conditions} held-out ocean conditions...")
    result = evaluate(agent, n_conditions=args.conditions)
    summary = result["summary"]
    for name, s in summary.items():
        print(f"  {name:15s} success {s['success_rate']:.1%}  "
              f"energy/km {s['mean_energy_per_km_kj']:.2f} kJ  "
              f"battery left {s['mean_battery_remaining_pct']:.1f}%  "
              f"speed {s['mean_ground_speed_ms']:.3f} m/s  "
              f"distance {s['mean_distance_km']:.1f} km")

    # Representative held-out ocean for the trajectory figure: pick the
    # condition closest to median surface current (not cherry-picked best).
    conds = result["conditions"]
    surf = sorted(c.surface_current_ms for c in conds)
    median_surf = surf[len(surf) // 2]
    rep = min(conds, key=lambda c: abs(c.surface_current_ms - median_surf))
    envs = {name: run_episode(name, rep, agent)[1] for name in summary}

    img_dir = ROOT / "docs" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    plot_trajectories(envs, Ocean(rep), img_dir / "trajectories_thermal_field.png")
    plot_comparison(summary, img_dir / "controller_comparison.png")
    plot_training_and_conditions(training_log, result["episodes"],
                                 img_dir / "training_and_conditions.png")

    out = {
        "config": {"training_episodes": args.episodes, "held_out_conditions": args.conditions,
                   "seed": args.seed, "target_distance_km": 20.0, "battery_kj": 24.0,
                   "note": "Physics-lite simulation with synthetic randomised ocean "
                           "conditions; not field data from a real glider."},
        "training_log": training_log,
        "held_out_summary": summary,
        "representative_ocean": {
            "surface_temp_c": rep.surface_temp_c, "thermocline_depth_m": rep.thermocline_depth_m,
            "surface_current_ms": rep.surface_current_ms, "jet_depth_m": rep.jet_depth_m,
            "jet_strength_ms": rep.jet_strength_ms},
        "runtime_s": round(time.time() - t0, 1),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(out, indent=2))
    print(f"Wrote results/results.json and 3 figures in docs/images/ "
          f"({out['runtime_s']}s total)")


if __name__ == "__main__":
    main()
