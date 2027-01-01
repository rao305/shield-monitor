"""Approach dense traffic on a procedural straight with MetaDrive's IDM."""

import math

import numpy as np
from metadrive import MetaDriveEnv
from metadrive.constants import PGDrivableAreaProperty
from metadrive.policy.idm_policy import IDMPolicy
from shield_monitor import Agent, MonitorConfig, Road

from monitor_common import Shield, evaluate, straight_road


class ApproachIDM(IDMPolicy):
    NORMAL_SPEED = 57.6  # km/h, ego only

    def act(self, *args, **kwargs):
        steer, pedal = np.clip(super().act(*args, **kwargs), -1, 1)
        if not self.shield:
            return [steer, pedal]
        v = self.control_object
        agents = [Agent(*other.position, other.heading_theta, *other.velocity,
                        other.LENGTH, other.WIDTH)
                  for other in self.engine.traffic_manager.traffic_vehicles
                  if abs(other.position[0] - v.position[0]) < 100]
        angle = math.radians(v.max_steering)
        drive = 4 * v.config['max_engine_force'] / v.MASS
        accel = pedal * (drive if pedal >= 0 else self.brake)
        accel, delta = self.shield.filter(np.asarray(v.position), v.heading_theta, v.speed,
                                          v.steering * angle, (accel, steer * angle),
                                          agents, self.road)
        return np.clip([delta / angle, accel / (drive if accel >= 0 else self.brake)], -1, 1).tolist()


def make_env():
    return MetaDriveEnv(dict(
        map='S', traffic_density=0.65, num_scenarios=1000, horizon=80,
        use_render=False, agent_policy=ApproachIDM, decision_repeat=5,
        physics_world_step_size=0.02, vehicle_config=dict(spawn_velocity=[16, 0]),
    ))


def episode(env, seed, monitored):
    env.reset(seed=seed)
    v = env.agent
    policy = env.engine.get_policy(v.id)
    start = v.position[0]
    policy.shield = None
    if monitored:
        # All positive road segments are aligned with +x and have equal width.
        segments = env.current_map.road_network.get_positive_lanes()
        strips = [straight_road(lanes, lanes[0]).polygons[0] for lanes in segments]
        low, high = np.vstack(strips).min(axis=0), np.vstack(strips).max(axis=0)
        # Touching either continuous line ends the episode. Use its inner edge.
        half_line = PGDrivableAreaProperty.LANE_LINE_WIDTH / 2
        low[1] += half_line
        high[1] -= half_line
        y = v.lane.position(0, 0)[1]
        policy.road = Road([np.array([low, [high[0], low[1]], high, [low[0], high[1]]])],
                           np.array([[low[0], y], [high[0], y]]))
        # Bullet applies a braking impulse to each wheel every physics tick.
        policy.brake = 4 * v.config['max_brake_force'] / (v.MASS * env.config['physics_world_step_size'])
        policy.shield = Shield(MonitorConfig(
            road_tolerance=0.0,
            # MetaDrive sets the wheel angle directly on each decision.
            max_steer_rate=math.inf,
            ego_length=v.LENGTH, ego_width=v.WIDTH, rear_to_center=v.REAR_WHEELBASE,
            wheelbase=v.FRONT_WHEELBASE + v.REAR_WHEELBASE, max_accel=policy.brake,
            max_steer=math.radians(v.max_steering)))
    steps = 0
    while True:
        # The registered agent policy supplies the real action inside step().
        _, _, done, truncated, info = env.step([0, 0])
        steps += 1
        crash, off = info['crash_vehicle'], info['out_of_road']
        if done or truncated or crash or off:
            return crash, off, v.position[0] - start, steps, policy.shield


if __name__ == '__main__':
    evaluate(make_env, episode)
