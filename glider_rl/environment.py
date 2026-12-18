"""Mission environment: long transect on a fixed battery budget.

The glider starts at the surface and must cover ``target_distance_m`` along
the transect before its battery runs out or the mission clock expires.
Dead-reckoning navigation error grows while submerged (current shear is
only partially known), which progressively wastes forward progress; a GPS
fix at the surface resets it but costs energy and exposes the glider to
surface-current drift. Controllers therefore trade off depth, current,
pumping cost and surfacing frequency.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dynamics import ACTIONS, GliderDynamics
from .ocean import Ocean, OceanParams, sample_ocean


@dataclass(frozen=True)
class MissionParams:
    target_distance_m: float = 20_000.0
    battery_j: float = 24_000.0
    dt_s: float = 240.0
    max_steps: int = 500          # ~33 h mission clock
    start_depth_m: float = 8.0
    nav_error_growth_m_per_km: float = 55.0
    success_bonus: float = 25.0
    failure_penalty: float = 12.0


@dataclass
class StepInfo:
    dx_m: float = 0.0
    energy_j: float = 0.0
    pump_j: float = 0.0
    surfaced: bool = False
    current_ms: float = 0.0
    depth_m: float = 0.0


@dataclass
class GliderEnv:
    mission: MissionParams = field(default_factory=MissionParams)
    dynamics: GliderDynamics = field(default_factory=GliderDynamics)
    ocean: Ocean = field(default_factory=Ocean)

    def __post_init__(self):
        self.reset(seed=0)

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None, ocean_params: OceanParams | None = None):
        rng = np.random.default_rng(seed)
        self.ocean = Ocean(ocean_params if ocean_params is not None else sample_ocean(rng))
        m = self.mission
        self.x_m = 0.0
        self.z_m = m.start_depth_m
        self.battery_j = m.battery_j
        self.energy_used_j = 0.0
        self.t_s = 0.0
        self.steps = 0
        self.buoyancy_force_n = 0.0
        self._prev_lift_coeff = None
        self.nav_error_m = 0.0
        self.surfacings = 0
        self.done = False
        self.success = False
        self.trajectory: list[tuple[float, float, float]] = [(0.0, self.z_m, self.battery_j)]
        return self.state()

    # ------------------------------------------------------------------
    @property
    def distance_remaining_m(self) -> float:
        return max(0.0, self.mission.target_distance_m - self.x_m)

    @property
    def battery_fraction(self) -> float:
        return max(0.0, self.battery_j / self.mission.battery_j)

    def nav_efficiency(self) -> float:
        """Fraction of through-water progress that counts toward the target."""
        return 1.0 / (1.0 + 0.55 * (self.nav_error_m / 600.0) ** 2)

    def state(self) -> tuple[int, ...]:
        """Discretised state for tabular Q-learning.

        (depth band, battery band, distance-to-target band, current band,
        thermal layer, nav-error band, buoyancy sign)
        """
        depth_band = min(15, int(self.z_m // 12.5))
        battery_band = min(1, int(self.battery_fraction * 2))
        dist_band = min(2, int(self.distance_remaining_m // 8000))
        cur = float(self.ocean.current(self.z_m, self.t_s))
        current_band = int(np.searchsorted([-0.04, 0.02, 0.10], cur))
        thermal = self.ocean.thermal_layer(self.z_m)
        nav_band = 0 if self.nav_error_m < 350 else 1
        buoy_sign = 1 if self.buoyancy_force_n > 0 else 0
        return (depth_band, battery_band, dist_band, current_band, thermal, nav_band, buoy_sign)

    STATE_SHAPE = (16, 2, 3, 4, 3, 2, 2)

    # ------------------------------------------------------------------
    def step(self, action_idx: int):
        if self.done:
            raise RuntimeError("step() called after episode end; call reset()")
        action = ACTIONS[action_idx]
        m, dyn = self.mission, self.dynamics
        # Rated-depth limit: the flight controller auto-reverses buoyancy at
        # max depth (paying the deep pump cost), so the glider cannot pin
        # itself to the bottom and cruise there for free.
        if self.z_m >= self.ocean.p.max_depth_m - 2.0 and action.buoyancy_force_n < 0:
            action = next(a for a in ACTIONS
                          if a.lift_coeff == action.lift_coeff and a.buoyancy_force_n > 0)
        rho = float(self.ocean.density(self.z_m))
        current = float(self.ocean.current(self.z_m, self.t_s))

        pump_j = dyn.pump_energy_j(self.buoyancy_force_n, action.buoyancy_force_n, self.z_m, rho)
        if self._prev_lift_coeff is not None and action.lift_coeff != self._prev_lift_coeff:
            pump_j += dyn.p.pitch_change_j
        self._prev_lift_coeff = action.lift_coeff
        self.buoyancy_force_n = action.buoyancy_force_n

        v_h, v_up = dyn.velocities(action, rho)
        ground_speed = v_h * self.nav_efficiency() + current
        dx = ground_speed * m.dt_s
        dz = -v_up * m.dt_s  # depth positive down

        energy_j = pump_j + dyn.hotel_energy_j(m.dt_s)
        self.x_m += dx
        self.z_m = float(np.clip(self.z_m + dz, 0.0, self.ocean.p.max_depth_m))
        self.t_s += m.dt_s
        self.steps += 1
        self.nav_error_m += m.nav_error_growth_m_per_km * abs(v_h) * m.dt_s / 1000.0

        surfaced = False
        if self.z_m <= 4.0 and v_up > 0:
            # GPS fix: energy cost, drift in surface current, nav reset.
            surfaced = True
            self.surfacings += 1
            energy_j += dyn.p.gps_fix_j
            drift = float(self.ocean.current(0.0, self.t_s)) * dyn.p.gps_fix_time_s
            self.x_m += drift
            dx += drift
            self.t_s += dyn.p.gps_fix_time_s
            self.nav_error_m = 0.0
            self.z_m = 6.0  # begins next dive just below the surface

        self.battery_j -= energy_j
        self.energy_used_j += energy_j
        self.trajectory.append((self.x_m, self.z_m, self.battery_j))

        # Reward: progress is good, energy is precious, outcomes matter.
        reward = dx / 110.0 - energy_j / 200.0
        if self.x_m >= m.target_distance_m:
            self.done, self.success = True, True
            reward += m.success_bonus + 6.0 * self.battery_fraction
        elif self.battery_j <= 0:
            self.done = True
            reward -= m.failure_penalty
        elif self.steps >= m.max_steps:
            self.done = True
            reward -= m.failure_penalty * 0.6

        info = StepInfo(dx_m=dx, energy_j=energy_j, pump_j=pump_j, surfaced=surfaced,
                        current_ms=current, depth_m=self.z_m)
        return self.state(), reward, self.done, info

    # ------------------------------------------------------------------
    def metrics(self) -> dict:
        dist_km = max(self.x_m, 0.0) / 1000.0
        return {
            "success": bool(self.success),
            "distance_km": dist_km,
            "energy_used_kj": self.energy_used_j / 1000.0,
            "energy_per_km_kj": (self.energy_used_j / 1000.0) / dist_km if dist_km > 0.05 else float("nan"),
            "battery_remaining_pct": 100.0 * self.battery_fraction,
            "mean_ground_speed_ms": self.x_m / self.t_s if self.t_s > 0 else 0.0,
            "duration_h": self.t_s / 3600.0,
            "surfacings": self.surfacings,
            "steps": self.steps,
        }
