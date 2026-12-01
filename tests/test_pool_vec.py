"""The many-pool environment's bookkeeping: pool-relative observations, and a pool whose episode
ends starting its next one inside step(). Gazebo itself is replaced by stand-ins."""
import math
import unittest

import numpy as np

try:
    from geometry_msgs.msg import Pose, Twist
    import gym_gazebo.envs.pool_gym_env.pool_vec_v0 as implementation
except ImportError as error:  # ROS (rospy, gazebo_msgs) is not installed here
    implementation = None

from watercraft.config import resolve
from watercraft.sim_env import configure, _apply_scales


class Publisher:
    def __init__(self):
        self.sent = []

    def publish(self, value):
        self.sent.append(value)


def pose_at(x, y, yaw=0.0):
    pose = Pose()
    pose.position.x, pose.position.y = x, y
    pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return pose


def make_env(pools=2, hold_steps=2):
    """The environment without Gazebo: boats go where the test puts them (env.boats, pool-relative)."""
    settings = resolve('train')
    settings['sim'].update(random_goals=False, random_goal_headings=False, random_start_heading=False,
                           domain_randomization=False)
    settings['task'].update(goal=[0.3, 0.0], goal_heading_deg=0.0, goal_hold_steps=hold_steps, max_episode_steps=5)
    _apply_scales(settings)
    env = implementation.GazeboPoolVecEnv.__new__(implementation.GazeboPoolVecEnv)
    env.pools = [implementation.Pool(index, origin) for index, origin in enumerate(implementation.pool_origins(pools))]
    env.num_pools = pools
    for index, pool in enumerate(env.pools):
        configure(pool, settings, index)
    env.left_pubs = [Publisher() for _ in env.pools]
    env.right_pubs = [Publisher() for _ in env.pools]
    env.pause = lambda: None
    env.boats = [(0.0, 0.0)] * pools
    env.placed = []

    def world_pose(pool):
        x, y = env.boats[pool.index]
        return pose_at(pool.origin_xy_m[0] + x, pool.origin_xy_m[1] + y)

    def place(pool, yaw):
        env.placed.append(pool.index)
        env.boats[pool.index] = (0.0, 0.0)
        return world_pose(pool), Twist()

    env._place_boat = place
    env._advance = lambda commands: ([(world_pose(pool), Twist()) for pool in env.pools], 0.1)
    return env, settings


@unittest.skipIf(implementation is None, 'ROS environment not importable')
class PoolVecTests(unittest.TestCase):
    def test_pools_are_laid_out_apart_with_pool_0_at_the_origin(self):
        origins = implementation.pool_origins(16)
        self.assertEqual(origins[0], (0.0, 0.0))
        self.assertEqual(len(set(origins)), 16)
        for index, (x, y) in enumerate(origins):  # a pool is 1.30 m by 0.60 m: neighbours must not overlap
            for other_x, other_y in origins[index + 1:]:
                self.assertTrue(abs(x - other_x) >= 1.30 or abs(y - other_y) >= 0.60)

    def test_observations_are_relative_to_each_pools_centre(self):
        env, settings = make_env()
        observations = env.reset()
        self.assertEqual(observations.shape, (2, 6))
        np.testing.assert_allclose(observations[0], observations[1])
        # the goal is 0.3 m ahead of the marker, which sits marker_offset_x_m ahead of the boat's origin
        ahead_m = 0.3 - settings['sim']['marker_offset_x_m']
        self.assertAlmostEqual(float(observations[0][0]), ahead_m / settings['policy']['position_scale_m'], places=5)

    def test_a_finished_pool_starts_its_next_episode_in_the_same_step(self):
        env, settings = make_env(hold_steps=2)
        env.reset()
        env.placed.clear()
        marker = settings['sim']['marker_offset_x_m']
        env.boats[0] = (0.3 - marker, 0.0)  # pool 0's boat sits on its goal; pool 1's stays at the start
        observations, rewards, dones, infos = env.step(np.zeros((2, 2)))
        self.assertEqual(list(dones), [False, False])  # held for one step of the two needed
        self.assertTrue(infos[0]['in_goal'])
        observations, rewards, dones, infos = env.step(np.zeros((2, 2)))
        self.assertEqual(list(dones), [True, False])
        self.assertTrue(infos[0]['reached'])
        self.assertEqual(env.placed, [0])  # only pool 0's boat was put back
        # the old episode's last observation (on the goal) and its totals are in info ...
        self.assertAlmostEqual(float(infos[0]['terminal_observation'][0]), 0.0, places=5)
        self.assertEqual((infos[0]['episode']['steps'], infos[0]['episode']['reached']), (2, True))
        self.assertAlmostEqual(infos[0]['episode']['final_dist'], 0.0, places=5)
        self.assertAlmostEqual(infos[0]['episode']['start_dist'], 0.3 - marker, places=5)
        # ... and the observation returned is the new episode's first: back at the start, counters cleared
        self.assertAlmostEqual(float(observations[0][0]), (0.3 - marker) / settings['policy']['position_scale_m'], places=5)
        self.assertEqual((env.pools[0].count, env.pools[0].hold_count), (0, 0))
        self.assertNotIn('episode', infos[1])
        self.assertEqual(env.pools[1].count, 2)  # pool 1 carried on undisturbed

    def test_a_timeout_is_not_a_reached_goal(self):
        env, settings = make_env()
        env.reset()
        for _ in range(5):  # max_episode_steps
            observations, rewards, dones, infos = env.step(np.zeros((2, 2)))
        self.assertEqual(list(dones), [True, True])
        for info in infos:
            self.assertFalse(info['reached'])
            self.assertTrue(info['TimeLimit.truncated'])
            self.assertEqual(info['episode']['steps'], 5)

    def test_step_rejects_actions_of_the_wrong_shape(self):
        env, _ = make_env()
        env.reset()
        with self.assertRaises(ValueError):
            env.step(np.zeros(2))


if __name__ == '__main__':
    unittest.main()
