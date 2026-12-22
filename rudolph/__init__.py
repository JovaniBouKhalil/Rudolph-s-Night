import gymnasium as gym

from rudolph.env import (RudolphEnv, RudolphConfig, RewardConfig, make_action, decode_action,
                         ACTION_NAMES, OBS_NAMES, OBS)

gym.register(id="Rudolph-v0", entry_point="rudolph.env:RudolphEnv")
gym.register(id="RudolphNoMemory-v0", entry_point="rudolph.env:RudolphEnv",
             kwargs={"memory": False})

__all__ = ["RudolphEnv", "RudolphConfig", "RewardConfig", "make_action", "decode_action",
           "ACTION_NAMES", "OBS_NAMES", "OBS"]
