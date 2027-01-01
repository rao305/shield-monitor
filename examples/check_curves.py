"""Compare the monitor's footprint check with simulator flags on executed poses."""

import argparse
from dataclasses import replace

import numpy as np
from shield_monitor.road import check_road_batch


def check(simulator):
    if simulator == 'metadrive':
        from metadrive_monitor import episode, make_env
    else:
        from highway_monitor import episode, make_env

    headings = []

    def observe(shield, road, position, heading, off):
        headings.append(heading)
        cfg = replace(shield.monitor.config, horizon_steps=1)
        boundary = check_road_batch(np.array([[position]]), np.array([[heading]]),
                                    road.polygons, cfg)[0]
        assert not off and not boundary, (len(headings), position, off, boundary)

    env = make_env(curved=True)
    try:
        crash, off, _, steps, shield = episode(env, 0, monitored=True, observe=observe)
        turn = np.ptp(np.unwrap(headings))
        assert not crash and not off and len(shield.times) == steps
        assert turn > 0.3, "Ego did not reach the bend"
        print(f'{simulator}: {steps} steps, {np.degrees(turn):.1f}° heading range, '
              '0 simulator departures, 0 footprint flags')
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('simulator', choices=['metadrive', 'highway'])
    check(parser.parse_args().simulator)
