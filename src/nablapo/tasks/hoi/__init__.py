"""Humanoid-object interaction: the G1 and one box object along a reference clip (docs/hoi.md)."""

from .blocks import Block, register_block
from .env import register_backward_surrogate, register_reward_hook, register_survival_factor
from .starts import register_start

__all__ = ["Block", "register_backward_surrogate", "register_block", "register_reward_hook",
           "register_survival_factor", "register_start"]
