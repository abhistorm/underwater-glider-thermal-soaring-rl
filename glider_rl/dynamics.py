"""Glider flight dynamics: lift/drag polar, buoyancy engine, energy accounting.

Steady-glide model. The buoyancy engine sets a net buoyancy force ``F_b``
(positive = positively buoyant, glider climbs). The wings convert that
vertical force into forward flight: with lift coefficient ``C_L`` chosen by
the pitch action and drag from the parabolic polar ``C_D = C_D0 + k C_L^2``,
the glide-path angle satisfies ``tan(gamma) = C_D / C_L`` and the speed
follows from force balance ``|F_b| = 0.5 * rho * v^2 * S * sqrt(C_L^2+C_D^2)``.

Energy costs modelled explicitly:

* **Buoyancy pump**: changing displaced volume by ``dV`` at depth ``z``
  costs ``dV * rho * g * z / eta`` joules, so pumping deep is expensive and
  pumping near the surface is cheap. Cold, dense deep water also changes the
  ``dV`` needed for a given force change.
* **Hotel load**: constant electronics draw.
* **GPS surfacing**: a fixed energy cost plus drift in the surface current
  while the fix is acquired.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.81


@dataclass(frozen=True)
class GliderParams:
    wing_area_m2: float = 0.16
    cd0: float = 0.020          # parasitic drag coefficient
    induced_k: float = 0.35     # induced drag factor
    pump_efficiency: float = 0.65
    pump_fixed_j: float = 25.0  # valve / motor start overhead per pump event
    hotel_load_w: float = 0.18  # electronics, sensors, flight computer
    gps_fix_j: float = 140.0
    pitch_change_j: float = 8.0  # internal mass-shift actuator
    gps_fix_time_s: float = 240.0


@dataclass(frozen=True)
class GlideAction:
    name: str
    lift_coeff: float        # set by pitch / angle of attack
    buoyancy_force_n: float  # signed net buoyancy the pump drives toward


# Pitch/buoyancy action set: three pitch settings (lift coefficient, set by
# shifting internal mass - cheap) crossed with buoyancy sign (set by the
# pump - expensive at depth). Near-optimal C_L gives the shallow, fast,
# efficient glide; high C_L gives a steep, slow climb/dive for escaping
# adverse layers or reaching the surface.
ACTIONS: tuple[GlideAction, ...] = (
    GlideAction("steep_dive",    lift_coeff=0.90, buoyancy_force_n=-1.5),
    GlideAction("cruise_dive",   lift_coeff=0.45, buoyancy_force_n=-1.5),
    GlideAction("shallow_dive",  lift_coeff=0.24, buoyancy_force_n=-1.5),
    GlideAction("shallow_climb", lift_coeff=0.24, buoyancy_force_n=+1.5),
    GlideAction("cruise_climb",  lift_coeff=0.45, buoyancy_force_n=+1.5),
    GlideAction("steep_climb",   lift_coeff=0.90, buoyancy_force_n=+1.5),
)


class GliderDynamics:
    def __init__(self, params: GliderParams | None = None):
        self.p = params or GliderParams()

    def drag_coeff(self, lift_coeff: float) -> float:
        return self.p.cd0 + self.p.induced_k * lift_coeff ** 2

    def optimal_lift_coeff(self) -> float:
        """C_L maximising lift-to-drag ratio for the parabolic polar."""
        return math.sqrt(self.p.cd0 / self.p.induced_k)

    def glide_angle_rad(self, action: GlideAction) -> float:
        """Signed glide-path angle; positive = climbing."""
        gamma = math.atan2(self.drag_coeff(action.lift_coeff), action.lift_coeff)
        return math.copysign(gamma, action.buoyancy_force_n)

    def glide_speed_ms(self, action: GlideAction, rho: float) -> float:
        """Steady speed along the glide path from buoyancy force balance."""
        cl, cd = action.lift_coeff, self.drag_coeff(action.lift_coeff)
        coeff = math.hypot(cl, cd)
        return math.sqrt(2.0 * abs(action.buoyancy_force_n) / (rho * self.p.wing_area_m2 * coeff))

    def velocities(self, action: GlideAction, rho: float) -> tuple[float, float]:
        """(horizontal, vertical) velocity through water; vertical + = up."""
        v = self.glide_speed_ms(action, rho)
        gamma = self.glide_angle_rad(action)
        return v * math.cos(gamma), v * math.sin(gamma)

    def pump_energy_j(self, force_from_n: float, force_to_n: float, z_m: float, rho: float) -> float:
        """Energy to change net buoyancy force at depth z.

        The displaced-volume change is ``dV = dF / (rho g)``; pushing that
        volume against ambient pressure ``rho g z`` costs ``dV * rho g z``
        before pump inefficiency. No change, no cost.
        """
        d_force = abs(force_to_n - force_from_n)
        if d_force < 1e-9:
            return 0.0
        d_volume = d_force / (rho * G)
        return d_volume * rho * G * max(z_m, 0.0) / self.p.pump_efficiency + self.p.pump_fixed_j

    def hotel_energy_j(self, dt_s: float) -> float:
        return self.p.hotel_load_w * dt_s
