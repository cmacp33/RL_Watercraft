#!/usr/bin/env python3
"""Drive every pool with random actions for sim.diagnostic_seconds and report what happened.

Run on a machine with the catkin workspace sourced (GAZEBO_GUI=true to watch):
    GAZEBO_GUI=false PYTHONPATH=src python3 tests/pools_diagnostic.py
This checks the many-pool environment (sim.pools in configs/train.json); it does not train a policy.
"""
import time

import numpy as np

from watercraft.config import resolve
from watercraft.sim_env import make_vector, close


def main():
    settings = resolve('train')
    pools = settings['sim'].get('pools', 1)
    env = make_vector(settings, settings['train']['seed'])
    rng = np.random.RandomState(0)
    try:
        started = time.monotonic()
        observations = env.reset()
        print('%d pools reset in %.2f s; first observations:' % (pools, time.monotonic() - started))
        print(np.round(observations, 3))

        sim_dts, episodes, steps = [], [], 0
        started = time.monotonic()
        while time.monotonic() - started < settings['sim']['diagnostic_seconds']:
            observations, rewards, dones, infos = env.step(rng.uniform(-1, 1, size=(pools, 2)))
            steps += 1
            sim_dts.append(infos[0]['sim_dt'])
            episodes += [info['episode'] for info in infos if 'episode' in info]
        elapsed = time.monotonic() - started

        period = settings['sim']['control_period_s']
        print('\n%d steps of %d pools in %.1f s: %.1f steps/s, %.0f transitions/s'
              % (steps, pools, elapsed, steps / elapsed, steps * pools / elapsed))
        print('simulated time per step: mean %.4f s, max %.4f s (control period %.2f s)'
              % (np.mean(sim_dts), np.max(sim_dts), period))
        print('simulation speed: %.1fx real time' % (np.sum(sim_dts) / elapsed))
        print('steps longer than 1.2 control periods: %d of %d' % (sum(dt > 1.2 * period for dt in sim_dts), steps))
        print('%d episodes finished (%d reached the goal); mean length %.0f steps'
              % (len(episodes), sum(e['reached'] for e in episodes),
                 np.mean([e['steps'] for e in episodes]) if episodes else float('nan')))
        print('boats now, relative to their pool centre (m); the walls are at x = +-0.65, y = +-0.30:')
        for pool in env.pools:
            pose, _ = env._true_boat_state(pool)
            print('  %-8s x %+.3f  y %+.3f  z %+.3f' % (pool.model_name, pose.position.x - pool.origin_xy_m[0],
                                                      pose.position.y - pool.origin_xy_m[1], pose.position.z))
    finally:
        close(env)


if __name__ == '__main__':
    main()
