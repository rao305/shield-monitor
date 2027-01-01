"""Configuration for the safety monitor."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MonitorConfig:
    """Tuning knobs for rollout and checks.

    Defaults mirror the ``shield_plan`` bicycle model and shield constants so results agree.
    """

    # Timing
    dt: float = 0.1
    horizon_steps: int = 30

    # Bicycle model
    wheelbase: float = 2.85
    rear_to_center: float = 1.422
    max_steer: float = 0.6
    max_accel: float = 4.0
    max_steer_rate: float = 0.6
    max_speed: float = 25.0

    # Ego box
    ego_length: float = 4.877
    ego_width: float = 1.967

    # Collision inflation (added to agent length/width)
    collision_padding: float = 0.3
    collision_padding_growth: float = 0.1

    # Road check
    road_tolerance: float = 0.25

    # Kinematic command limits. The limits themselves are exactly the bicycle limits
    # (``max_steer``, ``max_accel``); ``accel_tolerance`` and ``steer_tolerance`` default to
    # 0.0 so callers opt in to any slack.
    accel_tolerance: float = 0.0
    steer_tolerance: float = 0.0
    steer_check_min_speed: float = 1.0

    # Collision reporting. When True, a predicted overlap is ignored if every overlap is an
    # agent running into the ego from behind (a "braking cannot help" rear-end).
    ignore_rear_hits: bool = False

    # Fallback. Disable to return the plan verdict without computing a fallback trajectory.
    enable_fallback: bool = True

    # Tracker gains
    lookahead_min: float = 3.0
    lookahead_gain: float = 0.3
    position_gain: float = 0.3
