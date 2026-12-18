"""Figures generated from actual run data (no illustrative/mock plots)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .environment import GliderEnv
from .ocean import Ocean

LABELS = {"rl_agent": "RL agent (Q(λ))", "fixed_sawtooth": "Fixed sawtooth", "greedy_depth": "Greedy depth"}
COLORS = {"rl_agent": "#0b6e99", "fixed_sawtooth": "#c0392b", "greedy_depth": "#e67e22"}


def plot_trajectories(envs: dict[str, GliderEnv], ocean: Ocean, path: Path):
    """Sawtooth trajectories over the temperature field of one held-out ocean."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    xs = np.linspace(0, 20, 200)
    zs = np.linspace(0, ocean.p.max_depth_m, 160)
    temp = np.tile(ocean.temperature(zs)[:, None], (1, len(xs)))
    cf = ax.contourf(xs, zs, temp, levels=24, cmap="RdYlBu_r", alpha=0.85)
    fig.colorbar(cf, ax=ax, label="Water temperature (°C)")
    # Favourable-current jet core
    ax.axhline(ocean.p.jet_depth_m, color="white", lw=1.2, ls="--", alpha=0.9)
    ax.text(19.8, ocean.p.jet_depth_m - 6, f"subsurface jet core ({ocean.p.jet_strength_ms:.2f} m/s)",
            ha="right", fontsize=8, color="white")
    ax.axhline(ocean.p.thermocline_depth_m, color="black", lw=1.0, ls=":", alpha=0.7)
    ax.text(0.2, ocean.p.thermocline_depth_m - 6, "thermocline", fontsize=8)
    for name, env in envs.items():
        traj = np.array(env.trajectory)
        ax.plot(traj[:, 0] / 1000.0, traj[:, 1], color=COLORS[name], lw=1.6, label=LABELS[name])
    ax.set_xlim(0, 20); ax.set_ylim(ocean.p.max_depth_m, 0)
    ax.set_xlabel("Along-transect distance (km)"); ax.set_ylabel("Depth (m)")
    ax.set_title("Glider trajectories in one held-out ocean (temperature field)")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_comparison(summary: dict, path: Path):
    names = list(summary)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    panels = [("mean_energy_per_km_kj", "Energy per km (kJ/km)", "{:.2f}"),
              ("success_rate", "Mission success rate", "{:.0%}"),
              ("mean_battery_remaining_pct", "Battery remaining (%)", "{:.1f}")]
    for ax, (key, title, fmt) in zip(axes, panels):
        vals = [summary[n][key] for n in names]
        bars = ax.bar([LABELS[n] for n in names], vals, color=[COLORS[n] for n in names])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 1)
        ax.tick_params(axis="x", labelsize=8, rotation=12)
    fig.suptitle("Held-out evaluation: identical ocean conditions per controller")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_training_and_conditions(training_log: list[dict], episodes: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    eps = [r["episode"] for r in training_log]
    axes[0].plot(eps, [r["mean_return_last_100"] for r in training_log], color="#0b6e99", marker="o", ms=3)
    axes[0].set_xlabel("Training episode"); axes[0].set_ylabel("Mean return (last 100)")
    axes[0].set_title("Q(λ) training curve (randomised oceans)"); axes[0].grid(alpha=0.3)
    ax2 = axes[0].twinx()
    ax2.plot(eps, [r["success_rate_last_100"] for r in training_log], color="#27ae60", ls="--", marker="s", ms=3)
    ax2.set_ylabel("Success rate (last 100)", color="#27ae60"); ax2.set_ylim(0, 1.05)

    # Success by surface-current adversity tercile (held-out).
    rows = episodes["rl_agent"]
    surf = np.array([r["surface_current_ms"] for r in rows])
    edges = np.quantile(surf, [0, 1 / 3, 2 / 3, 1])
    labels = ["adverse\nsurface current", "mild", "favourable"]
    x = np.arange(3); width = 0.26
    for j, name in enumerate(episodes):
        vals = []
        for k in range(3):
            sel = [r for r in episodes[name]
                   if edges[k] <= r["surface_current_ms"] <= edges[k + 1] + (1e-9 if k == 2 else 0)]
            vals.append(np.mean([r["success"] for r in sel]) if sel else 0.0)
        axes[1].bar(x + (j - 1) * width, vals, width, label=LABELS[name], color=COLORS[name])
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Held-out success rate"); axes[1].set_ylim(0, 1.12)
    axes[1].set_title("Success by surface-current conditions"); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
