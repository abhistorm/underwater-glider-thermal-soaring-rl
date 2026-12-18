"""Randomised ocean model: thermal structure, density and depth-varying currents.

All quantities are SI. Depth ``z`` is positive downward (metres, 0 = surface).
The model is a deliberately simplified, physics-lite representation:

* Temperature follows a logistic thermocline between a warm mixed layer and
  cold deep water.
* Density increases as temperature falls (thermal expansion) and weakly with
  depth (compressibility), which changes the volume a buoyancy engine must
  displace to achieve a given net buoyancy force.
* Horizontal current is the sum of a surface layer current that decays with
  depth, a subsurface jet (a favourable current core at some depth), and a
  small semidiurnal tidal oscillation.
"""
from __future__ import annotations

from dataclasses import dataclass

import math

import numpy as np


@dataclass(frozen=True)
class OceanParams:
    surface_temp_c: float = 24.0
    deep_temp_c: float = 6.0
    thermocline_depth_m: float = 55.0
    thermocline_width_m: float = 9.0
    surface_current_ms: float = -0.12   # negative = adverse (against transect)
    jet_depth_m: float = 90.0
    jet_strength_ms: float = 0.22       # favourable subsurface jet
    jet_width_m: float = 32.0
    tidal_amplitude_ms: float = 0.03
    tidal_period_s: float = 12.42 * 3600.0
    max_depth_m: float = 200.0


def sample_ocean(rng: np.random.Generator) -> OceanParams:
    """Draw one randomised ocean condition (training / held-out evaluation)."""
    thermocline = float(rng.uniform(30.0, 90.0))
    return OceanParams(
        surface_temp_c=float(rng.uniform(17.0, 29.0)),
        deep_temp_c=float(rng.uniform(4.0, 8.0)),
        thermocline_depth_m=thermocline,
        thermocline_width_m=float(rng.uniform(6.0, 14.0)),
        surface_current_ms=float(rng.uniform(-0.24, 0.08)),
        # Subsurface jet sits just below the thermocline, so the thermal
        # layer in the state carries information about where it is.
        jet_depth_m=float(min(165.0, thermocline + rng.uniform(15.0, 50.0))),
        jet_strength_ms=float(rng.uniform(0.04, 0.26)),
        jet_width_m=float(rng.uniform(22.0, 45.0)),
        tidal_amplitude_ms=float(rng.uniform(0.0, 0.05)),
    )


class Ocean:
    def __init__(self, params: OceanParams | None = None):
        self.p = params or OceanParams()

    # -- thermal structure -------------------------------------------------
    def temperature(self, z: float | np.ndarray):
        """Water temperature (deg C) at depth z via a logistic thermocline."""
        p = self.p
        if np.isscalar(z):
            frac = 1.0 / (1.0 + math.exp((z - p.thermocline_depth_m) / p.thermocline_width_m))
        else:
            z = np.asarray(z, dtype=float)
            frac = 1.0 / (1.0 + np.exp((z - p.thermocline_depth_m) / p.thermocline_width_m))
        return p.deep_temp_c + (p.surface_temp_c - p.deep_temp_c) * frac

    def density(self, z: float | np.ndarray):
        """Seawater density (kg/m^3): colder and deeper water is denser."""
        return 1028.0 - 0.22 * (self.temperature(z) - 10.0) + 0.0045 * z

    def thermal_layer(self, z: float) -> int:
        """0 = mixed layer, 1 = thermocline, 2 = deep layer."""
        p = self.p
        if z < p.thermocline_depth_m - p.thermocline_width_m:
            return 0
        if z > p.thermocline_depth_m + p.thermocline_width_m:
            return 2
        return 1

    # -- currents ----------------------------------------------------------
    def current(self, z: float | np.ndarray, t_s: float = 0.0):
        """Along-transect current (m/s, positive = favourable) at depth z."""
        p = self.p
        if np.isscalar(z):
            surface = p.surface_current_ms * math.exp(-z / 25.0)
            jet = p.jet_strength_ms * math.exp(-((z - p.jet_depth_m) / p.jet_width_m) ** 2)
            tide = p.tidal_amplitude_ms * math.sin(2.0 * math.pi * t_s / p.tidal_period_s) * math.exp(-z / 60.0)
            return surface + jet + tide
        z = np.asarray(z, dtype=float)
        surface = p.surface_current_ms * np.exp(-z / 25.0)
        jet = p.jet_strength_ms * np.exp(-((z - p.jet_depth_m) / p.jet_width_m) ** 2)
        tide = p.tidal_amplitude_ms * np.sin(2.0 * np.pi * t_s / p.tidal_period_s) * np.exp(-z / 60.0)
        return surface + jet + tide

    def best_current_depth(self, t_s: float = 0.0) -> float:
        """Depth of the most favourable current (used by the greedy baseline)."""
        depths = np.linspace(2.0, self.p.max_depth_m - 2.0, 100)
        return float(depths[int(np.argmax(self.current(depths, t_s)))])

    def profile(self, n: int = 101):
        """Depth, temperature, density and current arrays for plotting."""
        z = np.linspace(0.0, self.p.max_depth_m, n)
        return z, self.temperature(z), self.density(z), self.current(z)
