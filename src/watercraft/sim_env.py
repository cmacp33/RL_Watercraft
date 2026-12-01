"""Build the Gazebo environments from configs/train.json: one pool, or many pools stepped together."""
import math
import time
import numpy as np


def _apply_scales(settings):
    """The observation scales and goal radius are module constants in the environment's code."""
    from watercraft import contract
    import gym_gazebo.envs.pool_gym_env.pool_gym_v0 as implementation
    implementation.GOAL_RADIUS_M = settings['task']['goal_radius_m']
    implementation.FORWARD_SPEED_SCALE_MPS = settings['policy']['forward_speed_scale_mps']
    implementation.YAW_RATE_SCALE_RADPS = settings['policy']['yaw_rate_scale_radps']
    contract.FORWARD_SPEED_SCALE_MPS = settings['policy']['forward_speed_scale_mps']
    contract.YAW_RATE_SCALE_RADPS = settings['policy']['yaw_rate_scale_radps']


def configure(pool, settings, seed):
    """Apply the task, sim and policy settings to one pool and seed its random draws."""
    for key in ('control_period_s', 'marker_offset_x_m', 'random_goals', 'goal_distance_range_m',
                'goal_bounds_m', 'domain_randomization', 'dr_ranges'):
        setattr(pool, key, settings['sim'][key])
    pool.position_scale_m = settings['policy']['position_scale_m']
    for key in ('max_episode_steps', 'distance_weight', 'heading_weight', 'step_penalty', 'goal_bonus'):
        setattr(pool, key, settings['task'][key])
    # Runs saved before the turning penalty existed have no spin_weight; evaluate them without it.
    pool.spin_weight = settings['task'].get('spin_weight', 0.0)
    # Runs saved before the goal hold existed ended the episode on first touch of the goal.
    pool.goal_hold_steps = settings['task'].get('goal_hold_steps', 1)
    pool.goal = np.asarray(settings['task']['goal'], dtype=np.float32)
    # Runs saved before heading targets existed steer by the bearing to the goal, with no heading condition.
    # Runs saved before this setting existed always started facing +x.
    pool.random_start_heading = settings['sim'].get('random_start_heading', False)
    pool.heading_mode = settings['policy'].get('heading_mode', 'bearing')
    if pool.heading_mode == 'target':
        pool.goal_heading = math.radians(settings['task']['goal_heading_deg'])
        pool.goal_heading_tolerance_rad = math.radians(settings['task']['goal_heading_tolerance_deg'])
        pool.heading_distance_scale_m = settings['task']['heading_distance_scale_m']
        pool.random_goal_headings = settings['sim']['random_goal_headings']
    pool._seed(seed)


def make(settings, seed):
    """The single-pool Gym environment: one episode at a time (evaluation, SAC, cross-entropy)."""
    import gym
    import gym_gazebo  # noqa: F401: registers the existing environment
    _apply_scales(settings)
    env = gym.make(settings['sim']['environment_id'])
    try:
        configure(env.unwrapped, settings, seed)
        time.sleep(settings['sim']['startup_wait_s'])
        return env
    except BaseException:
        stop(env)
        raise


def make_vector(settings, seed):
    """sim.pools pools in one Gazebo world, stepped together (PPO). Pool i draws its goals, start
    headings and randomisation from seed + i, so pool 0 matches the single-pool environment."""
    _apply_scales(settings)
    from gym_gazebo.envs.pool_gym_env.pool_vec_v0 import GazeboPoolVecEnv
    env = GazeboPoolVecEnv(settings['sim'].get('pools', 1))
    try:
        for index, pool in enumerate(env.pools):
            configure(pool, settings, seed + index)
        time.sleep(settings['sim']['startup_wait_s'])
        return env
    except BaseException:
        stop(env)
        raise


def stop(env):
    """Zero the thrusters and pause physics.

    Never raises: after Ctrl-C (SIGINT) rospy has already shut down, so these calls fail, and an
    exception here would skip the rest of the cleanup (final checkpoint, summary.json). If Gazebo
    really died mid-training, the next env.step() still fails loudly.
    """
    pool = env.unwrapped
    try:
        if hasattr(pool, 'halt'):  # many pools: every boat
            pool.halt()
            return
        if hasattr(pool, 'left_pub'):
            pool.left_pub.publish(0.0)
            pool.right_pub.publish(0.0)
        if hasattr(pool, 'pause'):
            pool.pause()
    except Exception as error:
        print(f'Warning: could not stop the simulator ({type(error).__name__}: {error})')


def close(env):
    """Stop this session; do not invoke the legacy global killall implementation."""
    try:
        stop(env)
    finally:
        process = getattr(env.unwrapped, '_roslaunch', None)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except TimeoutError:
                process.kill()
                process.wait()
            except __import__('subprocess').TimeoutExpired:
                process.kill()
                process.wait()
