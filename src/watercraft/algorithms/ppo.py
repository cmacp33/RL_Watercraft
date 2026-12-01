"""Proximal Policy Optimization: a Gaussian policy around the deployable actor, plus a critic.

Trains in the many-pool environment (watercraft.sim_env.make_vector): every iteration each of the
sim.pools pools takes steps_per_iteration / sim.pools steps with the same weights, then the network
is updated once on all of them together.
"""
import copy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from watercraft.config import path
from watercraft.policy import build, export, torch_state
from watercraft.logging import CsvLog, TensorBoardLog, EPISODE_FIELDS, heading_result, mean_heading_error
from watercraft.sim_env import stop

ITERATION_FIELDS = ['iter', 'elapsed_s', 'env_steps', 'loss', 'policy_loss', 'value_loss', 'entropy',
                    'approx_kl', 'clip_fraction', 'reward_mean', 'success_rate', 'mean_final_dist_m',
                    'mean_min_dist_m', 'mean_steps', 'noise_std', 'mean_final_heading_error_deg']
LOG_STD_RANGE = (-3.0, 0.5)  # exploration noise stays between about 0.05 and 1.65


# ---------------------------------------------------------------- 1. model
class ActorCritic(nn.Module):
    def __init__(self, policy_config, initial_log_std):
        super().__init__()
        self.actor = build(policy_config)  # the deployable 6 -> hidden -> 2 network
        self.critic = nn.Sequential(
            nn.Linear(policy_config['observation_size'], policy_config['hidden_size']), nn.ReLU(),
            nn.Linear(policy_config['hidden_size'], 1))
        self.log_std = nn.Parameter(torch.full((policy_config['action_size'],), float(initial_log_std)))

    def distribution(self, observations):
        mean = torch.tanh(self.actor(observations))  # same output the boat uses
        return torch.distributions.Normal(mean, self.log_std.clamp(*LOG_STD_RANGE).exp())

    def value(self, observations):
        return self.critic(observations).squeeze(-1)


def as_tensor(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32)


# ---------------------------------------------------------------- 2 + 3. acting and rollout
def collect_rollout(env, model, observations, steps_per_pool):
    """Step every pool steps_per_pool times, starting from observations (one row per pool).

    Episodes are not rounded up: a pool whose episode ends starts its next one inside env.step, and
    an episode still running at the last step carries on in the next iteration. Returns the rollout
    with the pools laid end to end (all of pool 0's steps, then pool 1's, ...), the episodes that
    finished, and the observations to continue from.
    """
    pools = len(observations)
    data, episodes = {}, []
    ends = np.zeros((steps_per_pool, pools), dtype=bool)
    try:
        for step in range(steps_per_pool):
            with torch.no_grad():
                tensor = as_tensor(observations)
                distribution = model.distribution(tensor)
                actions = distribution.sample()
                log_probs = distribution.log_prob(actions).sum(-1)
                values = model.value(tensor)
            next_observations, rewards, dones, infos = env.step(np.clip(actions.numpy(), -1.0, 1.0))
            # The observation each step led to. For a pool whose episode just ended, next_observations
            # already holds the first observation of its next episode, so take the old episode's last one.
            led_to = np.array(next_observations, dtype=np.float32, copy=True)
            for pool in np.flatnonzero(dones):
                led_to[pool] = infos[pool]['terminal_observation']
            with torch.no_grad():
                next_values = model.value(as_tensor(led_to)).numpy().copy()
            for pool in np.flatnonzero(dones):
                # Nothing follows a reached goal (inside the radius for task.goal_hold_steps in a row);
                # a timeout only stops the clock, so the critic's value stands.
                if infos[pool]['reached']:
                    next_values[pool] = 0.0
                episodes.append(infos[pool]['episode'])
            step_data = {'observations': observations, 'actions': actions.numpy(),  # the unclipped sample the log-prob belongs to
                         'log_probs': log_probs.numpy(), 'values': values.numpy(), 'rewards': rewards,
                         'next_values': next_values}
            for key, value in step_data.items():
                if key not in data:
                    data[key] = np.zeros((steps_per_pool,) + np.shape(value), dtype=np.float32)
                data[key][step] = value
            ends[step] = dones
            observations = next_observations
    finally:
        stop(env)
    # The rollout stops here but the episodes do not. Each pool's last step is marked as an end so that
    # compute_gae carries nothing over into the next pool's steps; its next_value is the critic's.
    ends[-1] = True
    rollout = {key: value.swapaxes(0, 1).reshape((steps_per_pool * pools,) + value.shape[2:])
               for key, value in dict(data, ends=ends).items()}
    return rollout, episodes, observations


# ---------------------------------------------------------------- 4. advantages
def compute_gae(rewards, values, next_values, ends, gamma, gae_lambda):
    """Return (advantages, returns) by walking backwards through the rollout.

    ends marks the last step of an episode and the last step each pool took in this rollout.
    """
    advantages = np.zeros(len(rewards), dtype=np.float32)
    advantage = 0.0
    for t in reversed(range(len(rewards))):
        if ends[t]:
            advantage = 0.0  # do not carry anything over from the next episode
        delta = rewards[t] + gamma * next_values[t] - values[t]
        advantage = delta + gamma * gae_lambda * advantage
        advantages[t] = advantage
    return advantages, advantages + values


# ---------------------------------------------------------------- 5. update
def update(model, optimizer, rollout, advantages, returns, config):
    observations, actions = as_tensor(rollout['observations']), as_tensor(rollout['actions'])
    old_log_probs, returns = as_tensor(rollout['log_probs']), as_tensor(returns)
    advantages = as_tensor(advantages)
    if len(advantages) > 1:
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    clip = config['clip_range']
    stats = {key: [] for key in ('loss', 'policy_loss', 'value_loss', 'entropy', 'approx_kl', 'clip_fraction')}
    for _ in range(config['epochs']):
        for index in torch.randperm(len(observations)).split(config['minibatch_size']):
            distribution = model.distribution(observations[index])
            log_probs = distribution.log_prob(actions[index]).sum(-1)
            entropy = distribution.entropy().sum(-1).mean()
            ratio = (log_probs - old_log_probs[index]).exp()
            policy_loss = -torch.min(ratio * advantages[index],
                                     ratio.clamp(1 - clip, 1 + clip) * advantages[index]).mean()
            value_loss = nn.functional.mse_loss(model.value(observations[index]), returns[index])
            loss = policy_loss + config['value_coef'] * value_loss - config['entropy_coef'] * entropy
            optimizer.zero_grad()
            loss.backward()
            # Clip the two networks separately so a large critic gradient cannot shrink the actor's step.
            nn.utils.clip_grad_norm_(list(model.actor.parameters()) + [model.log_std], config['max_grad_norm'])
            nn.utils.clip_grad_norm_(model.critic.parameters(), config['max_grad_norm'])
            optimizer.step()
            with torch.no_grad():
                for key, value in (('loss', loss), ('policy_loss', policy_loss), ('value_loss', value_loss),
                                   ('entropy', entropy), ('approx_kl', (old_log_probs[index] - log_probs).mean()),
                                   ('clip_fraction', ((ratio - 1).abs() > clip).float().mean())):
                    stats[key].append(value.item())
    return {key: float(np.mean(values)) for key, values in stats.items()}


# ---------------------------------------------------------------- 6. outer loop
def save_checkpoint(filename, model, optimizer, state, settings):
    payload = dict(state, model=model.state_dict(), optimizer=optimizer.state_dict(), settings=settings,
                   numpy_rng=np.random.get_state(), python_rng=random.getstate(), torch_rng=torch.get_rng_state())
    temporary = Path(filename).with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(filename)


def environment_rng(env):
    """The state of every pool's random generator (goals, start headings, randomisation)."""
    return [rng.get_state() if hasattr(rng, 'get_state') else copy.deepcopy(rng.bit_generator.state)
            for rng in (pool.np_random for pool in env.pools)]


def restore_environment_rng(env, saved):
    if not isinstance(saved, list):
        saved = [saved]  # a checkpoint from before training used several pools holds one pool's state
    for pool, state in zip(env.pools, saved):
        if hasattr(pool.np_random, 'set_state'):
            pool.np_random.set_state(state)
        else:
            pool.np_random.bit_generator.state = state


def save_actor(filename, weights, settings):
    torch.save(weights, filename)
    if settings['policy']['export_numpy']:
        export(filename)


def train(settings, env, directory, resume=None):
    config, options = settings['algorithm'], settings['train']
    directory = Path(directory)
    checkpoint_dir = directory / 'checkpoints'
    if config['steps_per_iteration'] % env.num_pools:
        raise ValueError(f"algorithm.steps_per_iteration ({config['steps_per_iteration']}) must be a multiple of "
                         f'the number of pools ({env.num_pools})')
    steps_per_pool = config['steps_per_iteration'] // env.num_pools
    model = ActorCritic(settings['policy'], config['initial_log_std'])
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    state = {'iteration': 0, 'episode_no': 0, 'total_goals': 0, 'elapsed_s': 0.0, 'env_steps': 0,
             'best_score': None, 'success_streak': 0, 'stop_reason': 'running'}
    if resume:
        state.update({key: resume[key] for key in state})
        model.load_state_dict(resume['model'])
        optimizer.load_state_dict(resume['optimizer'])
        np.random.set_state(resume['numpy_rng'])
        random.setstate(resume['python_rng'])
        torch.set_rng_state(resume['torch_rng'])
        if resume.get('environment_rng') is not None:
            restore_environment_rng(env, resume['environment_rng'])
    elif options['initialize_from']:
        model.actor.load_state_dict(torch_state(path(options['initialize_from'])))
    state['stop_reason'] = 'running'
    episode_log = CsvLog(directory / 'training.csv', EPISODE_FIELDS, append=bool(resume))
    iteration_log = CsvLog(directory / 'iterations.csv', ITERATION_FIELDS, append=bool(resume))
    tb = TensorBoardLog(str(directory / 'tensorboard'))
    started, previous_elapsed = time.monotonic(), state['elapsed_s']
    try:
        # Every pool starts an episode here (also after a resume: the episodes that were running when
        # the checkpoint was written are not continued). After that the pools run on from iteration to
        # iteration.
        observations = env.reset()
        while True:
            iteration = state['iteration']
            noise = float(model.log_std.clamp(*LOG_STD_RANGE).exp().mean())
            collected_actor = copy.deepcopy(model.actor.state_dict())  # the actor these episodes belong to
            rollout, episodes, observations = collect_rollout(env, model, observations, steps_per_pool)
            state['elapsed_s'] = previous_elapsed + time.monotonic() - started
            state['env_steps'] += len(rollout['rewards'])
            for episode in episodes:
                episode_log.write(iter=iteration, episode=state['episode_no'], total_reward=episode['reward'],
                    steps=episode['steps'], start_dist_m=episode['start_dist'], final_dist_m=episode['final_dist'],
                    min_dist_m=episode['min_dist'], reached=int(episode['reached']), goal_x_m=episode['goal'][0],
                    goal_y_m=episode['goal'][1], noise_std=noise, elapsed_s=state['elapsed_s'],
                    **episode['heading'])
                state['episode_no'] += 1
                state['total_goals'] += int(episode['reached'])
            # Statistics cover the episodes that finished during this iteration. There may be none, for
            # example in the first iteration when no boat reaches a goal and steps_per_pool is shorter
            # than an episode; then the columns are nan and best.pth and the stop rule are left alone.
            def mean(key):
                return float(np.mean([e[key] for e in episodes])) if episodes else float('nan')
            success, final_distance = mean('reached'), mean('final_dist')
            score = (success, -final_distance)
            if episodes and (state['best_score'] is None or score > state['best_score']):
                state['best_score'] = score
                save_actor(checkpoint_dir / 'best.pth', collected_actor, settings)
            advantages, returns = compute_gae(rollout['rewards'] * config['reward_scale'], rollout['values'],
                                              rollout['next_values'], rollout['ends'],
                                              config['gamma'], config['gae_lambda'])
            row = dict(update(model, optimizer, rollout, advantages, returns, config),
                iter=iteration, elapsed_s=state['elapsed_s'], env_steps=state['env_steps'],
                reward_mean=mean('reward'), success_rate=success,
                mean_final_dist_m=final_distance, mean_min_dist_m=mean('min_dist'),
                mean_steps=mean('steps'), noise_std=noise,
                mean_final_heading_error_deg=mean_heading_error([e['heading'] for e in episodes]))
            iteration_log.write(**row)
            tb.write(iteration, row)
            result = (f'success={success:.0%}, distance={final_distance:.3f}m' if episodes
                      else 'no episode finished')
            print(f"Iteration {iteration}: {result}, episodes={len(episodes)}, "
                  f"kl={row['approx_kl']:.4f}, std={noise:.2f}, steps={state['env_steps']}")
            state['iteration'] += 1
            if episodes:
                state['success_streak'] = state['success_streak'] + 1 if success >= config['stop_success'] else 0
            if state['success_streak'] >= config['stop_iterations']:
                state['stop_reason'] = 'solved'
            elif state['elapsed_s'] >= options['minutes'] * 60:
                state['stop_reason'] = 'time_limit'
            elif options['max_iterations'] is not None and state['iteration'] >= options['max_iterations']:
                state['stop_reason'] = 'iteration_limit'
            state['environment_rng'] = environment_rng(env)
            save_checkpoint(checkpoint_dir / 'latest.pt', model, optimizer, state, settings)
            if state['stop_reason'] != 'running':
                break
    except KeyboardInterrupt:
        state['stop_reason'] = 'interrupted'
    except BaseException as error:
        state['stop_reason'] = 'fault'
        state['fault'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        stop(env)
        episode_log.close()
        iteration_log.close()
        tb.close()
        save_actor(checkpoint_dir / 'final.pth', model.actor.state_dict(), settings)
        summary = {key: state[key] for key in ('iteration', 'episode_no', 'total_goals', 'elapsed_s', 'env_steps', 'stop_reason')}
        if 'fault' in state:
            summary['fault'] = state['fault']
        (directory / 'summary.json').write_text(json.dumps(summary, indent=2))
    return state
