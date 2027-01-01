"""Cruise in the initial lane on highway-v0, optionally filtering each action."""

import gymnasium as gym
import highway_env  # registers highway-v0
import numpy as np
from shield_monitor import Agent, MonitorConfig

from monitor_common import Shield, evaluate, straight_road


def make_env():
    return gym.make('highway-v0', config=dict(
        action=dict(type='ContinuousAction', acceleration_range=(-4, 4),
                    steering_range=(-0.6, 0.6)),
        policy_frequency=10, simulation_frequency=10, duration=10,
        lanes_count=3, vehicles_count=18, vehicles_density=1.6, offroad_terminal=True,
    ))


def episode(env, seed, monitored):
    env.reset(seed=seed)
    sim = env.unwrapped
    ego = sim.vehicle
    start, target_y = ego.position
    lanes = sim.road.network.all_side_lanes(ego.lane_index)
    road = straight_road([sim.road.network.get_lane(i) for i in lanes], ego.lane)
    # highway-env uses half the vehicle length as the yaw-rate denominator
    # with slip atan(tan(steering)/2), giving wheelbase ~ LENGTH.
    shield = Shield(MonitorConfig(ego_length=ego.LENGTH, ego_width=ego.WIDTH,
                                  wheelbase=ego.LENGTH, rear_to_center=ego.LENGTH / 2)) if monitored else None
    steps = 0
    while True:
        accel = np.clip(25 - ego.speed, -4, 4)
        steer = np.clip(0.07 * (target_y - ego.position[1]) - 0.9 * ego.heading, -0.6, 0.6)
        if shield:
            agents = [Agent(*v.position, v.heading, *v.velocity, v.LENGTH, v.WIDTH)
                      for v in sim.road.vehicles if v is not ego and abs(v.position[0] - ego.position[0]) < 100]
            accel, steer = shield.filter(ego.position, ego.heading, ego.speed, ego.action['steering'],
                                         (accel, steer), agents, road)
        action = np.clip([accel / 4, steer / 0.6], -1, 1).astype(np.float32)
        _, _, done, truncated, _ = env.step(action)
        steps += 1
        if done or truncated or ego.crashed or not ego.on_road:
            return ego.crashed, not ego.on_road, ego.position[0] - start, steps, shield


if __name__ == '__main__':
    evaluate(make_env, episode)
