"""Configure the existing Gym environment from configs/train.json without rewriting it."""
import math
import time
import numpy as np


def make(settings, seed):
    import gym
    import gym_gazebo  # noqa: F401: registers the existing environment
    from watercraft import contract
    import gym_gazebo.envs.pool_gym_env.pool_gym_v0 as implementation
    implementation.GOAL_RADIUS_M = settings['task']['goal_radius_m']
    implementation.FORWARD_SPEED_SCALE_MPS = settings['policy']['forward_speed_scale_mps']
    implementation.YAW_RATE_SCALE_RADPS = settings['policy']['yaw_rate_scale_radps']
    contract.FORWARD_SPEED_SCALE_MPS = settings['policy']['forward_speed_scale_mps']
    contract.YAW_RATE_SCALE_RADPS = settings['policy']['yaw_rate_scale_radps']
    env = gym.make(settings['sim']['environment_id'])
    try:
        pool = env.unwrapped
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
