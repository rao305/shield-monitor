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

    # Extra padding added to the agent boxes used to check *fallback candidates* only. Zero by
    # default so candidates are checked with the same inflation as the proposal.
    candidate_extra_padding: float = 0.0

    # Road check
    road_tolerance: float = 0.25

    # Kinematic command limits. The limits themselves are exactly the bicycle limits
    # (``max_steer``, ``max_accel``); ``accel_tolerance`` and ``steer_tolerance`` default to
    # 0.0 so callers opt in to any slack.
    accel_tolerance: float = 0.0
    steer_tolerance: float = 0.0
    steer_check_min_speed: float = 1.0

    # When False, fallback candidates are judged safe on collision and road checks only, with
    # no kinematic check (matching shield_plan's candidate filtering). True by default.
    candidate_check_kinematics: bool = True

    # Collision reporting. When True, a predicted overlap is ignored if every overlap is an
    # agent running into the ego from behind (a "braking cannot help" rear-end).
    ignore_rear_hits: bool = False

    # Rear-threat pull-away. When True, a proposal that is otherwise safe but has a closing
    # rear agent within ``rear_gap_trigger_m`` (or a rear-only predicted contact) may be
    # replaced by the strongest verified-safe accelerating escape candidate. Off by default.
    enable_rear_escape: bool = False
    rear_gap_trigger_m: float = 0.3

    # Fallback. Disable to return the plan verdict without computing a fallback trajectory.
    enable_fallback: bool = True

    # Tracker gains
    lookahead_min: float = 3.0
    lookahead_gain: float = 0.3
    position_gain: float = 0.3

    ego_reference: str = "center"

    # Require the entire ego box to stay in the buffered union at each predicted step.
    full_footprint: bool = False

    def __post_init__(self) -> None:
        if self.ego_reference not in ("center", "rear_axle"):
            raise ValueError("ego_reference must be 'center' or 'rear_axle'")

    @classmethod
    def shield_av_compat(cls) -> "MonitorConfig":
        """Preset matching ``shield_plan``'s ``SafetyShield`` defaults.

        shield_plan ignores rear-only predicted contacts (``ignore_rear_hits``), checks
        proposals with ``check_kinematics`` tolerances of 0.5 m/s^2 / 0.02 rad, has no
        kinematic check on fallback candidates, adds 0.1 m of extra agent inflation when
        filtering candidates, and uses a road margin of ``0.25 - 0.1 = 0.15`` m (its
        ``DrivableAreaChecker`` tolerance minus ``offroad_margin_m``). It also pulls away from
        an otherwise-safe proposal when a rear agent is closing in, enabled here as the
        rear-threat escape.
        """
        return cls(
            ignore_rear_hits=True,
            accel_tolerance=0.5,
            steer_tolerance=0.02,
            candidate_check_kinematics=False,
            candidate_extra_padding=0.1,
            road_tolerance=0.15,
            full_footprint=False,
            enable_rear_escape=True,
        )
