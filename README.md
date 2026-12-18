# Underwater Glider Thermal-Soaring RL

A physics-lite simulator and reinforcement-learning controller for an
autonomous underwater glider that must fly a **20 km transect on a 24 kJ
battery** by sawtooth gliding — exploiting a subsurface current jet below
the thermocline, avoiding adverse surface currents, pumping buoyancy where
it is cheap, and surfacing for GPS only when dead-reckoning error makes it
worthwhile.

> **Honesty note:** this is a simulation study. Ocean conditions are
> synthetic (randomised from the distributions in `glider_rl/ocean.py`), the
> glider model is a steady-glide approximation, and no field data from a
> real vehicle is used. All numbers below come from the actual run stored in
> [`results/results.json`](results/results.json) and are reproducible with
> one command.

## Results (held-out evaluation, 60 unseen ocean conditions)

Every controller faced the *identical* 60 randomised oceans (held-out seeds,
disjoint from training). The RL agent was trained for 8,000 episodes on
separately randomised oceans.

| Controller | Success rate | Energy / km | Battery left | Mean ground speed | Distance covered | GPS surfacings |
|---|---|---|---|---|---|---|
| RL agent (Watkins Q(λ)) | 46.7% | 1.23 kJ/km | 2.8% | 0.275 m/s | 19.08 km | 2.12 |
| Fixed sawtooth (12–175 m) | 38.3% | 1.27 kJ/km | 2.2% | 0.230 m/s | 18.80 km | 2.97 |
| **Greedy depth (tracks best current)** | **65.0%** | **1.17 kJ/km** | **5.9%** | **0.325 m/s** | **19.44 km** | 5.35 |

Reading the table honestly: the RL agent beats the classic fixed
sawtooth on every metric (46.7% vs 38.3% success, 1.23 vs 1.27 kJ/km)
without being told anything about the ocean it is flying in. It does
**not** beat the greedy depth controller — but that baseline is privileged:
it is handed the true current profile at every depth and simply oscillates
around the jet core, information a real glider does not have. The RL agent
only sees the banded local current estimate in its state, yet closes much
of the gap and surfaces far less often (2.1 vs 5.4 GPS fixes per mission).
Closing the remaining gap to the privileged baseline — e.g. with function
approximation or a learned current-profile belief state — is the natural
next step, and we report the gap rather than tuning the baseline down.

![Controller comparison](docs/images/controller_comparison.png)

![Trajectories in the temperature field](docs/images/trajectories_thermal_field.png)

*Trajectories in one representative held-out ocean (median surface current,
not cherry-picked): surface 23.9 °C, thermocline at 40 m, adverse surface
current −0.07 m/s, subsurface jet +0.17 m/s at 64 m.*

![Training curve and success by conditions](docs/images/training_and_conditions.png)

## The physics

**Ocean** (`glider_rl/ocean.py`) — temperature follows a logistic
thermocline between a warm mixed layer and cold deep water; density rises
as temperature falls and weakly with depth. Along-transect current is a
surface layer decaying with depth, plus a favourable subsurface jet just
below the thermocline, plus a small semidiurnal tide. Each episode samples
a new ocean: surface temperature 17–29 °C, thermocline 30–90 m, surface
current −0.24…+0.08 m/s (usually adverse), jet strength 0.04–0.26 m/s.

**Glider** (`glider_rl/dynamics.py`) — steady-glide flight from a parabolic
lift/drag polar `C_D = C_D0 + k·C_L²`. Pitch (internal mass shift, cheap)
sets `C_L`; the buoyancy engine (pump, expensive) sets net buoyancy
±1.5 N. Glide angle obeys `tan γ = C_D / C_L`; speed follows from force
balance. Energy costs are explicit:

- **Buoyancy pump:** changing displaced volume `ΔV` at depth `z` costs
  `ΔV·ρ·g·z/η` — reversing buoyancy at 180 m costs ~12× more than at 10 m.
  This single term drives most of the learned behaviour.
- **Hotel load:** 0.18 W electronics, always on — slow flight is not free.
- **GPS surfacing:** 140 J plus drift in the surface current during the
  fix; resets dead-reckoning error, which otherwise grows while submerged
  and progressively wastes forward progress.

**Mission** (`glider_rl/environment.py`) — 20 km transect, 24 kJ battery,
4-minute control steps, ~33 h clock. Reward is progress minus energy, with
a completion bonus scaled by battery remaining.

## The agent

Tabular **Watkins Q(λ)** (`glider_rl/agent.py`, α = 0.05 with late decay,
γ = 0.995, λ = 0.85, ε decayed 1.0 → 0.02) over a discretised state —
depth band, battery band, distance-to-target band, local current-estimate
band, thermal layer (mixed / thermocline / deep), navigation-error band,
buoyancy sign: 4,608 states × 6 pitch/buoyancy actions. Eligibility traces
matter here because the payoff of an expensive deep pump reversal arrives
many steps later as a long favourable-current ride. Training uses a battery
curriculum (32 kJ annealed to the real 24 kJ budget by mid-training) so the
agent experiences completed missions early; evaluation always uses 24 kJ.
A rated-depth limit auto-reverses buoyancy at 200 m, so the agent cannot
exploit the simulator by pinning itself to the bottom.

**Baselines** (`glider_rl/baselines.py`) — a classic fixed sawtooth
(cruise pitch, 12–175 m, GPS every 5 km) and a greedy depth controller that
oscillates around the depth of maximum favourable current using the true
current profile.

## Run it

```bash
pip install -r requirements.txt
python3 run_experiment.py            # trains, evaluates, writes results + figures (~2 min)
python3 -m unittest discover -s tests -v   # 38 tests
```

Options: `--episodes`, `--conditions`, `--seed`. Everything is seeded and
deterministic; re-running reproduces the table above.

## Project layout

```
glider_rl/
  ocean.py        randomised thermal/current ocean model
  dynamics.py     lift/drag polar, buoyancy pump + hotel + GPS energy
  environment.py  mission MDP: state discretisation, reward, metrics
  agent.py        Watkins Q(lambda) + training loop
  baselines.py    fixed sawtooth and greedy-depth controllers
  evaluation.py   held-out evaluation on identical conditions
  plotting.py     figures from actual run data
run_experiment.py CLI: train -> evaluate -> results/results.json + docs/images/
tests/            38 unit tests (physics invariants, energy accounting,
                  agent updates, determinism)
```

## Limitations

- Steady-glide approximation: no transient pitch dynamics, stall, waves,
  or 3D manoeuvring; currents vary with depth and time but not along-track.
- The current "estimate" in the state is the true local current banded —
  a real glider would estimate it noisily from flight-model residuals.
- Battery, pump efficiency and hotel load are plausible-order parameters,
  not calibrated to a specific vehicle (Slocum/Seaglider-class).
- Tabular Q(λ) is exact for this discretisation but would not scale to
  continuous state; it is a clean, reproducible baseline for function
  approximation follow-ups.

## License

MIT — see [LICENSE](LICENSE).
