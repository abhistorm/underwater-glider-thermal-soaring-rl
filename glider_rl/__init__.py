"""Underwater glider thermal-soaring RL: physics-lite simulator + Q(λ) agent."""
from .agent import QLambdaAgent, train_agent
from .dynamics import ACTIONS, GliderDynamics
from .environment import GliderEnv, MissionParams
from .evaluation import evaluate, run_episode
from .ocean import Ocean, OceanParams, sample_ocean

__all__ = ["ACTIONS", "GliderDynamics", "GliderEnv", "MissionParams", "Ocean",
           "OceanParams", "QLambdaAgent", "evaluate", "run_episode", "sample_ocean",
           "train_agent"]
__version__ = "1.0.0"
