"""Unit tests: physics invariants, energy accounting, agent updates, determinism.

Run with:  python3 -m unittest discover -s tests -v
"""
import math
import unittest

import numpy as np

from glider_rl.agent import QLambdaAgent, train_agent
from glider_rl.baselines import FixedSawtoothController, GreedyDepthController
from glider_rl.dynamics import ACTIONS, GliderDynamics
from glider_rl.environment import GliderEnv, MissionParams
from glider_rl.evaluation import evaluate, run_episode
from glider_rl.ocean import Ocean, OceanParams, sample_ocean


class TestOcean(unittest.TestCase):
    def setUp(self):
        self.ocean = Ocean(OceanParams())

    def test_surface_warmer_than_deep(self):
        self.assertGreater(self.ocean.temperature(0), self.ocean.temperature(200))

    def test_temperature_monotonic_decreasing(self):
        temps = self.ocean.temperature(np.linspace(0, 200, 50))
        self.assertTrue(np.all(np.diff(temps) <= 1e-9))

    def test_density_increases_with_depth(self):
        self.assertLess(self.ocean.density(0), self.ocean.density(200))

    def test_density_in_realistic_range(self):
        for z in (0, 50, 100, 200):
            self.assertTrue(1015 < self.ocean.density(z) < 1040)

    def test_jet_is_current_maximum_near_its_depth(self):
        best = self.ocean.best_current_depth()
        self.assertAlmostEqual(best, self.ocean.p.jet_depth_m, delta=15)

    def test_surface_current_decays_with_depth(self):
        o = Ocean(OceanParams(surface_current_ms=-0.2, jet_strength_ms=0.0,
                              tidal_amplitude_ms=0.0))
        self.assertLess(o.current(0), o.current(100))  # adverse layer fades

    def test_thermal_layers_ordered(self):
        self.assertEqual(self.ocean.thermal_layer(5), 0)
        self.assertEqual(self.ocean.thermal_layer(self.ocean.p.thermocline_depth_m), 1)
        self.assertEqual(self.ocean.thermal_layer(195), 2)

    def test_sample_ocean_deterministic_and_bounded(self):
        a = sample_ocean(np.random.default_rng(3))
        b = sample_ocean(np.random.default_rng(3))
        self.assertEqual(a, b)
        self.assertTrue(30 <= a.thermocline_depth_m <= 90)
        self.assertTrue(a.jet_depth_m <= 165)
        self.assertTrue(-0.24 <= a.surface_current_ms <= 0.08)

    def test_scalar_and_array_current_agree(self):
        zs = np.array([0.0, 40.0, 90.0, 180.0])
        arr = self.ocean.current(zs, t_s=1000.0)
        for z, v in zip(zs, arr):
            self.assertAlmostEqual(float(self.ocean.current(float(z), 1000.0)), float(v), places=9)


class TestDynamics(unittest.TestCase):
    def setUp(self):
        self.dyn = GliderDynamics()

    def test_drag_polar_parabolic(self):
        self.assertAlmostEqual(self.dyn.drag_coeff(0.0), self.dyn.p.cd0)
        self.assertGreater(self.dyn.drag_coeff(0.9), self.dyn.drag_coeff(0.24))

    def test_optimal_lift_maximises_lift_to_drag(self):
        cl_star = self.dyn.optimal_lift_coeff()
        ld = lambda cl: cl / self.dyn.drag_coeff(cl)
        self.assertGreater(ld(cl_star), ld(cl_star * 0.5))
        self.assertGreater(ld(cl_star), ld(cl_star * 2.0))

    def test_glide_angle_sign_matches_buoyancy(self):
        for action in ACTIONS:
            gamma = self.dyn.glide_angle_rad(action)
            self.assertEqual(math.copysign(1, gamma), math.copysign(1, action.buoyancy_force_n))

    def test_shallow_action_has_smallest_glide_angle(self):
        angles = [abs(self.dyn.glide_angle_rad(a)) for a in ACTIONS]
        self.assertEqual(min(angles), angles[2])  # shallow_dive

    def test_speed_positive_and_finite(self):
        for action in ACTIONS:
            v = self.dyn.glide_speed_ms(action, rho=1025.0)
            self.assertTrue(0.05 < v < 1.0)

    def test_velocities_consistent_with_speed(self):
        for action in ACTIONS:
            vh, vup = self.dyn.velocities(action, rho=1025.0)
            self.assertAlmostEqual(math.hypot(vh, vup),
                                   self.dyn.glide_speed_ms(action, 1025.0), places=9)
            self.assertGreater(vh, 0)  # always flies forward through water

    def test_pump_cost_grows_with_depth(self):
        shallow = self.dyn.pump_energy_j(-1.5, 1.5, z_m=10, rho=1025)
        deep = self.dyn.pump_energy_j(-1.5, 1.5, z_m=180, rho=1028)
        self.assertGreater(deep, 5 * shallow)

    def test_pump_no_change_no_cost(self):
        self.assertEqual(self.dyn.pump_energy_j(1.5, 1.5, z_m=100, rho=1025), 0.0)

    def test_pump_cost_scales_with_force_change(self):
        small = self.dyn.pump_energy_j(0.0, 1.5, z_m=100, rho=1025)
        big = self.dyn.pump_energy_j(-1.5, 1.5, z_m=100, rho=1025)
        self.assertGreater(big, small)

    def test_hotel_load_linear(self):
        self.assertAlmostEqual(self.dyn.hotel_energy_j(3600),
                               self.dyn.p.hotel_load_w * 3600)


class TestEnvironment(unittest.TestCase):
    def test_reset_state_within_shape(self):
        env = GliderEnv(); state = env.reset(seed=1)
        self.assertEqual(len(state), len(GliderEnv.STATE_SHAPE))
        for band, size in zip(state, GliderEnv.STATE_SHAPE):
            self.assertTrue(0 <= band < size)

    def test_step_consumes_energy_and_time(self):
        env = GliderEnv(); env.reset(seed=1)
        _, _, _, info = env.step(2)
        self.assertGreater(info.energy_j, 0)
        self.assertLess(env.battery_j, env.mission.battery_j)
        self.assertGreater(env.t_s, 0)

    def test_energy_accounting_exact(self):
        env = GliderEnv(); env.reset(seed=5)
        total = 0.0
        while not env.done:
            _, _, _, info = env.step(2 if env.z_m < 120 else 3)
            total += info.energy_j
        self.assertAlmostEqual(total, env.energy_used_j, places=6)
        self.assertAlmostEqual(env.mission.battery_j - env.battery_j,
                               env.energy_used_j, places=6)

    def test_depth_stays_in_bounds(self):
        env = GliderEnv(); env.reset(seed=2)
        while not env.done:
            env.step(0)  # steep dive forever
            self.assertTrue(0 <= env.z_m <= env.ocean.p.max_depth_m)

    def test_rated_depth_limit_auto_reverses_buoyancy(self):
        env = GliderEnv(); env.reset(seed=2)
        env.z_m = env.ocean.p.max_depth_m - 1.0
        env.step(2)  # tries to keep diving at the depth limit
        self.assertGreater(env.buoyancy_force_n, 0)  # forced to climb

    def test_surfacing_resets_nav_error_and_costs(self):
        env = GliderEnv(); env.reset(seed=2)
        env.z_m = 12.0; env.nav_error_m = 900.0
        surfaced = False
        for _ in range(10):
            _, _, _, info = env.step(3)  # shallow climb
            if info.surfaced:
                surfaced = True
                break
        self.assertTrue(surfaced)
        self.assertLess(env.nav_error_m, 100)
        self.assertEqual(env.surfacings, 1)

    def test_nav_error_grows_submerged_and_hurts_efficiency(self):
        env = GliderEnv(); env.reset(seed=2)
        eff0 = env.nav_efficiency()
        for _ in range(30):
            env.step(2)
        self.assertGreater(env.nav_error_m, 0)
        self.assertLess(env.nav_efficiency(), eff0)

    def test_episode_terminates(self):
        env = GliderEnv(); env.reset(seed=9)
        steps = 0
        while not env.done and steps < 5000:
            env.step(1 if env.z_m < 100 else 4); steps += 1
        self.assertTrue(env.done)
        self.assertLessEqual(steps, env.mission.max_steps)

    def test_step_after_done_raises(self):
        env = GliderEnv(mission=MissionParams(battery_j=10.0))
        env.reset(seed=0); env.step(2)
        self.assertTrue(env.done)
        with self.assertRaises(RuntimeError):
            env.step(2)

    def test_determinism_same_seed_same_trajectory(self):
        trajs = []
        for _ in range(2):
            env = GliderEnv(); env.reset(seed=42)
            while not env.done:
                env.step(2 if env.z_m < 130 else 3)
            trajs.append((env.x_m, env.energy_used_j, env.steps))
        self.assertEqual(trajs[0], trajs[1])

    def test_metrics_keys_and_ranges(self):
        env = GliderEnv(); env.reset(seed=3)
        while not env.done:
            env.step(2 if env.z_m < 130 else 3)
        m = env.metrics()
        for key in ("success", "distance_km", "energy_per_km_kj",
                    "battery_remaining_pct", "mean_ground_speed_ms", "surfacings"):
            self.assertIn(key, m)
        self.assertTrue(0 <= m["battery_remaining_pct"] <= 100)


class TestAgentAndBaselines(unittest.TestCase):
    def test_q_update_moves_toward_reward(self):
        agent = QLambdaAgent(alpha=0.5, lam=0.0, seed=0)
        s, s2 = (0,) * 7, (1,) * 7
        before = agent.q[s + (0,)]
        agent.update(s, 0, reward=10.0, next_state=s2, done=True)
        self.assertGreater(agent.q[s + (0,)], before)

    def test_traces_cut_on_exploratory_action(self):
        agent = QLambdaAgent(alpha=0.1, lam=0.8, seed=0)
        s, s2 = (0,) * 7, (1,) * 7
        agent.q[s2] = np.arange(6, dtype=float)  # greedy next action = 5
        agent.update(s, 0, 1.0, s2, done=False, next_action=0)  # exploratory
        self.assertTrue(np.all(agent.e == 0))

    def test_epsilon_schedule_decays(self):
        agent = QLambdaAgent()
        self.assertGreater(agent.epsilon(0, 1000), agent.epsilon(500, 1000))
        self.assertAlmostEqual(agent.epsilon(999, 1000), agent.epsilon_end)

    def test_greedy_act_is_deterministic(self):
        agent = QLambdaAgent(seed=0)
        agent.q[(0,) * 7] = [0, 0, 5, 0, 0, 0]
        self.assertEqual(agent.act((0,) * 7, epsilon=0.0), 2)

    def test_baselines_complete_episodes(self):
        for name in ("fixed_sawtooth", "greedy_depth"):
            metrics, env = run_episode(name, OceanParams())
            self.assertTrue(env.done)
            self.assertGreater(metrics["distance_km"], 5)

    def test_greedy_surfaces_periodically(self):
        metrics, _ = run_episode("greedy_depth", OceanParams())
        self.assertGreaterEqual(metrics["surfacings"], 1)

    def test_short_training_runs_and_evaluates(self):
        agent, log = train_agent(episodes=30, seed=1)
        self.assertTrue(log)
        result = evaluate(agent, n_conditions=4)
        for name in ("rl_agent", "fixed_sawtooth", "greedy_depth"):
            s = result["summary"][name]
            self.assertTrue(0 <= s["success_rate"] <= 1)
            self.assertGreater(s["mean_energy_per_km_kj"], 0)

    def test_evaluation_conditions_identical_across_controllers(self):
        agent, _ = train_agent(episodes=10, seed=1)
        result = evaluate(agent, n_conditions=5)
        for name, rows in result["episodes"].items():
            self.assertEqual([r["condition"] for r in rows], list(range(5)))


if __name__ == "__main__":
    unittest.main()
