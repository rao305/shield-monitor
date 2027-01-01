"""Cruise in the initial lane on highway-v0 or racetrack-v1."""

from itertools import pairwise

import gymnasium as gym
import highway_env  # registers highway-v0
import numpy as np
from shield_monitor import Agent, MonitorConfig

from monitor_common import Shield, evaluate, lane_road


def make_env(curved=False):
    return gym.make('racetrack-v1' if curved else 'highway-v0', config=dict(
        action=dict(type='ContinuousAction', longitudinal=True, acceleration_range=(-4, 4),
                    steering_range=(-0.6, 0.6)),
        policy_frequency=10, simulation_frequency=10, duration=6 if curved else 10, other_vehicles=0,
        lanes_count=3, vehicles_count=18, vehicles_density=1.6, offroad_terminal=True,
    ))


def episode(env, seed, monitored, observe=None):
    env.reset(seed=seed)
    sim = env.unwrapped
    ego = sim.vehicle
    start, target_y = ego.position
    network = sim.road.network
    curved = env.spec.id == 'racetrack-v1'
    # Include the next bend beyond the six-second drive for the prediction horizon.
    edges = pairwise('abcde') if curved else [ego.lane_index[:2]]
    segments = [network.graph[a][b] for a, b in edges]
    target = ego.lane_index[-1]
    road = lane_road(segments, target) if monitored else None
    # highway-env uses half the vehicle length as the yaw-rate denominator
    # with slip atan(tan(steering)/2), giving wheelbase ~ LENGTH.
    shield = Shield(MonitorConfig(ego_length=ego.LENGTH, ego_width=ego.WIDTH,
                                  wheelbase=ego.LENGTH, rear_to_center=ego.LENGTH / 2)) if monitored else None
    steps = 0
    while True:
        accel = np.clip((10 if curved else 25) - ego.speed, -4, 4)
        if curved:
            lane = network.get_lane((*ego.lane_index[:2], target))
            s, lateral = lane.local_coordinates(ego.position)
            error = lane.heading_at(s + ego.LENGTH) - ego.heading
            steer = np.clip(1.5 * np.sin(error) - 0.12 * lateral, -0.6, 0.6)
        else:
            steer = np.clip(0.07 * (target_y - ego.position[1]) - 0.9 * ego.heading, -0.6, 0.6)
        if shield:
            agents = [Agent(*v.position, v.heading, *v.velocity, v.LENGTH, v.WIDTH)
                      for v in sim.road.vehicles if v is not ego and abs(v.position[0] - ego.position[0]) < 100]
            accel, steer = shield.filter(ego.position, ego.heading, ego.speed, ego.action['steering'],
                                         (accel, steer), agents, road)
        action = np.clip([accel / 4, steer / 0.6], -1, 1).astype(np.float32)
        _, _, done, truncated, _ = env.step(action)
        steps += 1
        if monitored and observe:
            observe(shield, road, ego.position, ego.heading, not ego.on_road)
        if done or truncated or ego.crashed or not ego.on_road:
            return ego.crashed, not ego.on_road, ego.position[0] - start, steps, shield


if __name__ == '__main__':
    evaluate(make_env, episode)
