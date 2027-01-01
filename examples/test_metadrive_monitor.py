"""Run with the MetaDrive environment from examples/README.md."""

import unittest

from metadrive_monitor import episode, make_env


class MetaDriveTest(unittest.TestCase):
    def test_monitored_road_departures(self):
        env = make_env()
        try:
            for seed in (21, 30, 40):
                with self.subTest(seed=seed):
                    _, off_road, _, _, _ = episode(env, seed, monitored=True)
                    self.assertFalse(off_road)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
