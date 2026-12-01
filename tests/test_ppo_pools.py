"""PPO collection across several pools: a fixed number of steps per pool, episodes ending at
different times, and what follows each episode's last step. Uses a fake simulator; no Gazebo."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from watercraft.algorithms import ppo


class FakePools:
    """Stands in for the many-pool Gazebo environment. Pool i's episodes last lengths[i] steps and end
    by reaching the goal if reached[i], otherwise by timing out. Every step pays reward 1.
    An observation is [pool, episode number, steps taken in the episode, 0, 0, 0], so a test can tell
    exactly which moment an observation belongs to."""

    def __init__(self, lengths, reached):
        self.lengths, self.reached = list(lengths), list(reached)
        self.num_pools = len(self.lengths)
        self.pools = [SimpleNamespace(np_random=np.random.RandomState(index)) for index in range(self.num_pools)]
        self.stopped = 0
        self.actions = []

    @property
    def unwrapped(self):
        return self

    def halt(self):  # what watercraft.sim_env.stop calls on the many-pool environment
        self.stopped += 1

    def _observation(self, pool):
        return np.array([pool, self.episode[pool], self.steps[pool], 0, 0, 0], dtype=np.float32)

    def reset(self):
        self.episode, self.steps = [0] * self.num_pools, [0] * self.num_pools
        return np.stack([self._observation(pool) for pool in range(self.num_pools)])

    def step(self, actions):
        self.actions.append(np.array(actions))
        observations, dones, infos = [], [], []
        for pool in range(self.num_pools):
            self.steps[pool] += 1
            done = self.steps[pool] == self.lengths[pool]
            reached = done and self.reached[pool]
            info = {'reached': reached, 'goal_dist_m': 0.0 if reached else 0.5}
            if done:
                info['terminal_observation'] = self._observation(pool)
                info['episode'] = dict(reward=float(self.lengths[pool]), steps=self.lengths[pool], start_dist=1.0,
                                       final_dist=info['goal_dist_m'], min_dist=info['goal_dist_m'], reached=reached,
                                       goal=[1.0, 0.0], heading={'goal_heading_deg': '', 'final_heading_error_deg': ''})
                self.episode[pool] += 1
                self.steps[pool] = 0
            observations.append(self._observation(pool))
            dones.append(done)
            infos.append(info)
        return np.stack(observations), np.ones(self.num_pools, dtype=np.float32), np.array(dones), infos


class FakeModel:
    """A policy whose critic reads the observation back: value = 100 * pool + 10 * episode + step."""

    def distribution(self, observations):
        return torch.distributions.Normal(torch.zeros(len(observations), 2), torch.ones(len(observations), 2))

    def value(self, observations):
        return 100 * observations[..., 0] + 10 * observations[..., 1] + observations[..., 2]


class CollectRolloutTests(unittest.TestCase):
    def test_every_pool_takes_exactly_the_steps_asked_for(self):
        env = FakePools(lengths=[3, 5], reached=[True, False])
        rollout, episodes, observations = ppo.collect_rollout(env, FakeModel(), env.reset(), 4)
        self.assertEqual(len(env.actions), 4)
        for key in ('observations', 'actions', 'log_probs', 'values', 'rewards', 'next_values', 'ends'):
            self.assertEqual(len(rollout[key]), 8, key)
        # pools are laid end to end: pool 0's four steps, then pool 1's
        np.testing.assert_array_equal(rollout['observations'][:, 0], [0, 0, 0, 0, 1, 1, 1, 1])
        # pool 0: steps 0, 1, 2 of episode 0, then step 0 of episode 1; pool 1: steps 0..3 of episode 0
        np.testing.assert_array_equal(rollout['observations'][:, 1], [0, 0, 0, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(rollout['observations'][:, 2], [0, 1, 2, 0, 0, 1, 2, 3])
        # only pool 0's first episode finished; pool 1's is still running and was not rounded up
        self.assertEqual([(e['steps'], e['reached']) for e in episodes], [(3, True)])
        np.testing.assert_array_equal(observations, [[0, 1, 1, 0, 0, 0], [1, 0, 4, 0, 0, 0]])
        self.assertGreater(env.stopped, 0)

    def test_an_unfinished_episode_carries_on_in_the_next_rollout(self):
        env = FakePools(lengths=[5, 5], reached=[True, True])
        rollout, episodes, observations = ppo.collect_rollout(env, FakeModel(), env.reset(), 4)
        self.assertEqual(episodes, [])
        rollout, episodes, observations = ppo.collect_rollout(env, FakeModel(), observations, 4)
        self.assertEqual([e['steps'] for e in episodes], [5, 5])
        np.testing.assert_array_equal(rollout['observations'][:4, 2], [4, 0, 1, 2])

    def test_what_follows_the_last_step_of_an_episode(self):
        env = FakePools(lengths=[3, 3], reached=[True, False])
        rollout, _, _ = ppo.collect_rollout(env, FakeModel(), env.reset(), 4)
        # Pool 0 reached its goal at its third step: nothing follows. Its fourth step is cut off by the
        # end of the rollout, so the critic's value of where it led (episode 1, step 1) follows.
        np.testing.assert_array_equal(rollout['next_values'][:4], [1, 2, 0, 11])
        # Pool 1 timed out at its third step: the critic's value of the timed-out episode's last
        # observation (episode 0, step 3) follows, not of the next episode's first (episode 1, step 0).
        np.testing.assert_array_equal(rollout['next_values'][4:], [101, 102, 103, 111])
        # ends: the episode ends, and each pool's last step in the rollout
        np.testing.assert_array_equal(rollout['ends'], [0, 0, 1, 1, 0, 0, 1, 1])

    def test_advantages_do_not_leak_between_pools_or_episodes(self):
        env = FakePools(lengths=[3, 5], reached=[True, False])
        rollout, _, _ = ppo.collect_rollout(env, FakeModel(), env.reset(), 4)
        gamma, lam = 0.9, 0.8
        advantages, returns = ppo.compute_gae(rollout['rewards'], rollout['values'], rollout['next_values'],
                                              rollout['ends'], gamma, lam)
        # the same sum written out by hand for every step
        delta = rollout['rewards'] + gamma * rollout['next_values'] - rollout['values']
        expected = np.array([
            delta[0] + gamma * lam * (delta[1] + gamma * lam * delta[2]),  # pool 0, episode 0
            delta[1] + gamma * lam * delta[2],
            delta[2],                                                      # reached: the episode ends
            delta[3],                                                      # cut off by the end of the rollout
            delta[4] + gamma * lam * (delta[5] + gamma * lam * (delta[6] + gamma * lam * delta[7])),  # pool 1
            delta[5] + gamma * lam * (delta[6] + gamma * lam * delta[7]),
            delta[6] + gamma * lam * delta[7],
            delta[7],
        ])
        np.testing.assert_allclose(advantages, expected, rtol=1e-5)
        np.testing.assert_allclose(returns, expected + rollout['values'], rtol=1e-5)


if __name__ == '__main__':
    unittest.main()
