#!/usr/bin/env python3
"""Many pools in one Gazebo world, stepped together.

One gzserver holds `pools` copies of the pool from boat.world, laid out in a grid, with one boat in
each (models boat_0, boat_1, ...). A step publishes every boat's thrust, runs physics for one
control period and reads every boat's state, so one step returns `pools` transitions for roughly
the wall-clock cost of one.

The task itself (goal, hold count, reward, randomisation) is the single-pool environment's: each
pool is a GazeboPoolv0Env without a Gazebo connection of its own.

Differences from the single-pool environment:
  - pause, unpause and reset_world act on the whole world, so every pool steps together and a
    boat is put back with set_model_state instead of reset_world;
  - physics is capped lower (PHYSICS_RATE_HZ) so that pausing stays prompt with many boats;
  - boat states are read with the get_model_state service, not the /gazebo/model_states topic;
  - a pool whose episode ends starts its next episode inside the same step() call. The observation
    returned for it is the new episode's first one; the old episode's last observation is in
    info['terminal_observation'] and its totals in info['episode'].
"""
import atexit
import math
import os
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np
import rospy
from gazebo_msgs.msg import ModelState
from gazebo_msgs.srv import GetModelState, SetModelState, SpawnModel
from geometry_msgs.msg import Pose
from std_msgs.msg import Float32
from std_srvs.srv import Empty

from gym_gazebo.envs import gazebo_env
from gym_gazebo.envs.pool_gym_env.pool_gym_v0 import GazeboPoolv0Env
from policy_contract import gazebo_thrust_action
from watercraft.logging import heading_result

PACKAGE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'ros_ws', 'src', 'boat_gazebo'))
LAUNCH_PATH = os.path.join(PACKAGE_PATH, 'launch', 'boat.launch')
WORLD_PATH = os.path.join(PACKAGE_PATH, 'worlds', 'boat.world')
BOAT_XACRO_PATH = os.path.join(PACKAGE_PATH, 'urdf', 'enph479_boat.xacro')

# Distance between neighbouring pool centres. A pool is 1.30 m by 0.60 m (boat.world), so this
# leaves 0.30 m of open water between pools.
POOL_PITCH_M = (1.60, 0.90)
# Height of the boat's keel when it floats level and still; the z in boat.launch.
SPAWN_Z_M = -0.028
# Physics steps per wall-clock second (real_time_update_rate) in the many-pool world; x the world's
# max_step_size (0.004 s) = speed vs real time, so 1500 = 6x. boat.world uses 2500 for its single
# boat, but the physics thread must have idle time: a pause request waits for it, and physics keeps
# running meanwhile. Measured with 16 pools on this project's 28-core machine (40 steps each):
#   2500 Hz or uncapped: physics never idles, pause takes 100-190 ms, a 0.1 s step lasts over 1 s
#   2000 Hz: pause 0.9 ms, step 0.103 s mean, 0.140 s max
#   1500 Hz: pause 0.7 ms, step 0.102 s mean, 0.132 s max
#   1000 Hz: pause 0.6 ms, step 0.101 s mean, 0.108 s max
# Lower it for more pools or a slower machine; step() warns when steps run long.
PHYSICS_RATE_HZ = 1500
# step() warns when a step lasted more than this many control periods of simulated time.
LONG_STEP_FACTOR = 1.5


def pool_origins(pools):
	"""World (x, y) of each pool's centre: a near-square grid, pool 0 at the world origin."""
	columns = int(math.ceil(math.sqrt(pools)))
	return [((index % columns) * POOL_PITCH_M[0], (index // columns) * POOL_PITCH_M[1]) for index in range(pools)]


def write_world(origins, filename):
	"""Write boat.world with its pool walls repeated at every origin and physics capped at
	PHYSICS_RATE_HZ.

	Each wall stays a model of its own, as in boat.world. Merged into one static model with a link
	per wall, the walls loaded but boats drove straight through them.
	"""
	tree = ET.parse(WORLD_PATH)
	world = tree.getroot().find('world')
	walls = [model for model in world.findall('model') if model.get('name', '').startswith('wall')]
	if len(walls) != 4:
		raise RuntimeError('Expected the four pool walls (wall1..wall4) in %s, found %d' % (WORLD_PATH, len(walls)))
	world.find('physics').find('real_time_update_rate').text = str(PHYSICS_RATE_HZ)
	for wall in walls:
		world.remove(wall)
		pose = [float(value) for value in wall.find('pose').text.split()]
		for index, (x, y) in enumerate(origins):
			copy = ET.SubElement(world, 'model', name='pool%d_%s' % (index, wall.get('name')))
			ET.SubElement(copy, 'pose').text = ' '.join('%.6g' % value for value in [pose[0] + x, pose[1] + y] + pose[2:])
			for part in wall:
				if part.tag != 'pose':
					copy.append(part)

	# Start the Gazebo window looking straight down at the whole grid (x to the right, y up).
	xs, ys = [x for x, _ in origins], [y for _, y in origins]
	width = max(xs) - min(xs) + POOL_PITCH_M[0]
	height = max(ys) - min(ys) + POOL_PITCH_M[1]
	camera_z = 1.1 * max(width, 1.8 * height) / 2.0 / math.tan(math.radians(30.0))
	camera = ET.SubElement(ET.SubElement(world, 'gui'), 'camera', name='user_camera')
	ET.SubElement(camera, 'pose').text = '%.3f %.3f %.3f 0 1.5707 1.5708' % (
		(max(xs) + min(xs)) / 2.0, (max(ys) + min(ys)) / 2.0, camera_z)
	tree.write(filename, xml_declaration=True, encoding='utf-8')


def yaw_of(pose):
	q = pose.orientation
	return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Pool(GazeboPoolv0Env):
	"""The task of one pool: goal, hold count, reward and randomisation, as in the single-pool
	environment, but with no Gazebo connection of its own."""

	def __init__(self, index, origin_xy_m):
		self._init_task()
		self.index = index
		self.model_name = 'boat_%d' % index
		self.origin_xy_m = origin_xy_m
		# totals of the episode in progress, reported in info['episode'] when it ends
		self.episode_reward = 0.0
		self.episode_start_dist_m = 0.0
		self.episode_min_dist_m = 0.0


class GazeboPoolVecEnv(gazebo_env.GazeboEnv):
	"""`pools` pools in one Gazebo world. reset() and step() work on arrays with one row per pool."""

	def __init__(self, pools):
		if pools < 1:
			raise ValueError('pools must be at least 1')
		origins = pool_origins(pools)
		handle, self.world_file = tempfile.mkstemp(prefix='boat_pools_', suffix='.world')
		os.close(handle)
		atexit.register(lambda name=self.world_file: os.path.exists(name) and os.remove(name))
		write_world(origins, self.world_file)
		gazebo_env.GazeboEnv.__init__(self, LAUNCH_PATH,
									  launch_args=['world_file:=' + self.world_file, 'spawn_boat:=false'])

		self.pools = [Pool(index, origin) for index, origin in enumerate(origins)]
		self.num_pools = pools

		# Gazebo services. Persistent connections: these are called every step or every reset, and a
		# new connection per call costs more than the call.
		for name in ('pause_physics', 'unpause_physics', 'get_model_state', 'set_model_state', 'spawn_urdf_model'):
			rospy.wait_for_service('/gazebo/' + name, timeout=60)
		self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty, persistent=True)
		self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty, persistent=True)
		self.model_state_proxy = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState, persistent=True)
		self.set_model_state_proxy = rospy.ServiceProxy('/gazebo/set_model_state', SetModelState, persistent=True)

		self.left_pubs = [rospy.Publisher('/%s/thrusters/left_thrust_cmd' % pool.model_name, Float32, queue_size=10)
						  for pool in self.pools]
		self.right_pubs = [rospy.Publisher('/%s/thrusters/right_thrust_cmd' % pool.model_name, Float32, queue_size=10)
						   for pool in self.pools]

		# Boat states come from the get_model_state service (about 0.06 ms per boat), which answers
		# with the state at the moment of the call. Subscribing to /gazebo/model_states instead makes
		# gzserver publish every model on every physics step, which costs physics time, and this
		# process cannot keep up with that stream, so the newest message it holds may be out of date.
		self._long_steps = 0

		self._spawn_boats()

	# ------------------------------------------------------------------ Gazebo access
	def _spawn_boats(self):
		"""Put one boat at the centre of every pool, each with its own thruster topics."""
		urdf = subprocess.check_output(['xacro', BOAT_XACRO_PATH, 'namespace:=__BOAT__']).decode()
		spawn = rospy.ServiceProxy('/gazebo/spawn_urdf_model', SpawnModel)
		for pool in self.pools:
			pose = Pose()
			pose.position.x, pose.position.y, pose.position.z = pool.origin_xy_m[0], pool.origin_xy_m[1], SPAWN_Z_M
			pose.orientation.w = 1.0
			result = spawn(pool.model_name, urdf.replace('__BOAT__', pool.model_name), '/', pose, 'world')
			if not result.success:
				raise RuntimeError('Could not spawn %s: %s' % (pool.model_name, result.status_message))
		for pool in self.pools:
			self._true_boat_state(pool)  # waits until gzserver knows the boat

	def _true_boat_state(self, pool):
		"""A boat's pose and twist straight from gzserver (service call, so it reflects right now)."""
		deadline = time.time() + 15.0  # wall-clock; the boat may still be spawning right after launch
		while True:
			result = self.model_state_proxy(pool.model_name, 'world')
			if result.success:
				return result.pose, result.twist
			if time.time() > deadline:
				raise RuntimeError('get_model_state failed for %s: %s' % (pool.model_name, result.status_message))
			time.sleep(0.2)

	def _place_boat(self, pool, yaw):
		"""Put a (paused) boat at the centre of its pool, at rest and level, facing yaw; return the
		pose and twist gzserver reports afterwards, after checking it really got there."""
		target_x = pool.origin_xy_m[0] + pool.spawn_xy_m[0]
		target_y = pool.origin_xy_m[1] + pool.spawn_xy_m[1]
		state = ModelState()
		state.model_name = pool.model_name
		state.reference_frame = 'world'
		state.pose.position.x, state.pose.position.y, state.pose.position.z = target_x, target_y, SPAWN_Z_M
		state.pose.orientation.z = math.sin(yaw / 2.0)
		state.pose.orientation.w = math.cos(yaw / 2.0)
		for attempt in range(1, pool.reset_attempts + 1):
			result = self.set_model_state_proxy(state)
			pose, twist = self._true_boat_state(pool)
			offset_m = math.hypot(pose.position.x - target_x, pose.position.y - target_y)
			got = yaw_of(pose)
			heading_error = math.atan2(math.sin(got - yaw), math.cos(got - yaw))
			if (result.success and offset_m <= pool.spawn_tolerance_m
					and abs(heading_error) <= pool.start_heading_tolerance_rad):
				return pose, twist
			print('reset: %s is %.3f m and %.1f deg from its start pose after set_model_state (attempt %d/%d): %s'
				  % (pool.model_name, offset_m, math.degrees(heading_error), attempt, pool.reset_attempts,
					 result.status_message))
		raise RuntimeError('Could not put %s at its start pose after %d set_model_state calls'
						   % (pool.model_name, pool.reset_attempts))

	def _advance(self, commands):
		"""Apply one [left, right] thrust command per boat and run physics for one control period.
		Returns (one (pose, twist) per pool, simulated seconds that passed). Physics is paused on return."""
		# Commands go out while physics is still paused, so every boat has its new command when
		# physics starts and none of them runs on the previous one for the first few physics steps.
		for left_pub, right_pub, command in zip(self.left_pubs, self.right_pubs, commands):
			left_pub.publish(float(command[0]))
			right_pub.publish(float(command[1]))
		period = self.pools[0].control_period_s
		step_start = rospy.get_time()  # sim time (use_sim_time)
		self.unpause()
		rospy.sleep(period)
		self.pause()  # pause right away so the step lasts ~control_period_s of sim time
		states = [self._true_boat_state(pool) for pool in self.pools]
		sim_dt = rospy.get_time() - step_start
		if sim_dt > LONG_STEP_FACTOR * period:
			self._long_steps += 1
			if self._long_steps in (1, 10, 100) or self._long_steps % 1000 == 0:
				print('Warning: a %.2f s control step lasted %.2f s of simulated time (%d long steps so far). '
					  'If this keeps happening, physics cannot keep up: lower PHYSICS_RATE_HZ in pool_vec_v0.py.'
					  % (period, sim_dt, self._long_steps))
		return states, sim_dt

	def halt(self):
		"""Zero every thruster and pause physics (what watercraft.sim_env.stop calls)."""
		for publisher in self.left_pubs + self.right_pubs:
			publisher.publish(0.0)
		self.pause()

	# ------------------------------------------------------------------ episodes
	def _start_episode(self, pool):
		"""Put the pool's boat back and begin a new episode; returns its first observation."""
		# same order of random draws as the single-pool reset(): start heading, goal, goal heading
		yaw = pool.np_random.uniform(-math.pi, math.pi) if pool.random_start_heading else 0.0
		pose, twist = self._place_boat(pool, yaw)
		self.left_pubs[pool.index].publish(0.0)
		self.right_pubs[pool.index].publish(0.0)
		observation = pool._begin_episode(pose, twist)
		pool.episode_reward = 0.0
		pool.episode_start_dist_m = pool.episode_min_dist_m = pool.goal_distance_m()
		return observation

	def reset(self):
		"""Start a new episode in every pool; returns observations of shape (pools, 6)."""
		self.pause()  # nothing may move between placing a boat and reading where it is
		return np.stack([self._start_episode(pool) for pool in self.pools])

	def step(self, actions):
		"""actions: (pools, 2). Returns observations (pools, 6), rewards (pools,), dones (pools,) and
		one info dict per pool, as in the single-pool environment."""
		actions = np.asarray(actions, dtype=np.float32)
		if actions.shape != (self.num_pools, 2):
			raise ValueError('Expected actions of shape (%d, 2), got %s' % (self.num_pools, actions.shape))
		commands = [pool.actuate(gazebo_thrust_action(action)) for pool, action in zip(self.pools, actions)]
		states, sim_dt = self._advance(commands)

		observations = np.zeros((self.num_pools, 6), dtype=np.float32)
		rewards = np.zeros(self.num_pools, dtype=np.float32)
		dones = np.zeros(self.num_pools, dtype=bool)
		infos = []
		for pool, command, (pose, twist) in zip(self.pools, commands, states):
			observation, reward, done, info = pool._score_step(pool._observation_from(pose, twist), command, sim_dt)
			pool.episode_reward += reward
			pool.episode_min_dist_m = min(pool.episode_min_dist_m, info['goal_dist_m'])
			if done:
				info['terminal_observation'] = observation
				info['episode'] = dict(reward=pool.episode_reward, steps=pool.count,
									   start_dist=pool.episode_start_dist_m, final_dist=info['goal_dist_m'],
									   min_dist=pool.episode_min_dist_m, reached=info['reached'],
									   goal=list(map(float, pool.goal)), heading=heading_result(pool, info))
				observation = self._start_episode(pool)
			observations[pool.index], rewards[pool.index], dones[pool.index] = observation, reward, done
			infos.append(info)
		return observations, rewards, dones, infos
