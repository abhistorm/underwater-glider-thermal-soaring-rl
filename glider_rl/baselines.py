"""Non-learning baseline controllers.

* ``FixedSawtoothController``: the classic textbook profile — cruise-pitch
  sawtooth between a shallow and a deep bound, surfacing for GPS on a fixed
  distance schedule regardless of currents or thermocline.
* ``GreedyDepthController``: myopically targets the depth of the most
  favourable current (it is given the true current profile, which flatters
  it) and picks the pitch that gets there, surfacing on the same schedule.
  It has no notion of pump cost at depth, battery state or future current.
"""
from __future__ import annotations

from .environment import GliderEnv

# Action indices (see dynamics.ACTIONS)
STEEP_DIVE, CRUISE_DIVE, SHALLOW_DIVE = 0, 1, 2
SHALLOW_CLIMB, CRUISE_CLIMB, STEEP_CLIMB = 3, 4, 5


class FixedSawtoothController:
    name = "fixed_sawtooth"

    def __init__(self, shallow_m: float = 12.0, deep_m: float = 175.0,
                 surface_every_km: float = 5.0):
        self.shallow_m, self.deep_m = shallow_m, deep_m
        self.surface_every_m = surface_every_km * 1000.0
        self.reset()

    def reset(self):
        self.diving = True
        self.last_surface_x = 0.0
        self._seen_surfacings = 0

    def act(self, env: GliderEnv) -> int:
        if env.surfacings != self._seen_surfacings:
            self._seen_surfacings = env.surfacings
            self.last_surface_x = env.x_m
        if env.x_m - self.last_surface_x >= self.surface_every_m:
            return CRUISE_CLIMB
        if self.diving and env.z_m >= self.deep_m:
            self.diving = False
        elif not self.diving and env.z_m <= self.shallow_m:
            self.diving = True
        return CRUISE_DIVE if self.diving else CRUISE_CLIMB


class GreedyDepthController:
    name = "greedy_depth"

    def __init__(self, surface_every_km: float = 5.0, band_m: float = 40.0):
        self.surface_every_m = surface_every_km * 1000.0
        self.band_m = band_m
        self.reset()

    def reset(self):
        self.last_surface_x = 0.0
        self.oscillating_up = False
        self._seen_surfacings = 0

    def act(self, env: GliderEnv) -> int:
        if env.surfacings != self._seen_surfacings:
            self._seen_surfacings = env.surfacings
            self.last_surface_x = env.x_m
        if env.x_m - self.last_surface_x >= self.surface_every_m:
            return CRUISE_CLIMB
        target = env.ocean.best_current_depth(env.t_s)
        # Hysteresis oscillation around the favourable-current depth.
        if env.z_m <= target - self.band_m:
            self.oscillating_up = False
        elif env.z_m >= target + self.band_m:
            self.oscillating_up = True
        return SHALLOW_CLIMB if self.oscillating_up else SHALLOW_DIVE
