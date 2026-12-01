"""Real-boat control rate: commands go out at control_period_s on average.

update() runs once per camera frame, so a tick can only land on a frame. Restarting the timer
from each (late) tick rounds every period up to a whole number of frames: at 30 fps a 0.1 s
period became 0.100 or 0.133 s (about 8.5 commands a second), and about 6 on a slower loop.
"""
import unittest
from unittest.mock import patch

import numpy as np

import watercraft.deploy.__main__ as deploy


def commands_per_second(frame_period_s, jitter_s, seconds=60.0, period_s=0.1):
    """Drive the controller with camera frames and count the commands it sends."""
    random = np.random.default_rng(0)
    sent = []
    with patch.object(deploy, 'CONTROLLER', 'p'), patch.object(deploy, 'CONTROL_PERIOD_S', period_s), \
            patch.object(deploy, 'send_policy_action', lambda ser, action: sent.append(1) or (0, 0)):
        controller = deploy.MotorController()
        now = 0.0
        while now < seconds:
            controller.update(None, None, False, now)
            now += frame_period_s + random.uniform(-jitter_s, jitter_s)
    return len(sent) / seconds, sent


class ControlRateTests(unittest.TestCase):
    def test_30_fps_camera_gives_10_commands_per_second(self):
        rate, _ = commands_per_second(1 / 30, jitter_s=0.002)
        self.assertAlmostEqual(rate, 10.0, delta=0.2)

    def test_slow_loop_still_averages_10_commands_per_second(self):
        # 83 ms per frame is the case that gave 6 commands a second.
        rate, _ = commands_per_second(0.083, jitter_s=0.003)
        self.assertAlmostEqual(rate, 10.0, delta=0.2)

    def test_loop_slower_than_the_period_sends_once_per_frame(self):
        rate, _ = commands_per_second(0.150, jitter_s=0.0)
        self.assertAlmostEqual(rate, 1 / 0.150, delta=0.2)

    def test_no_burst_of_commands_after_a_stall(self):
        sent = []
        with patch.object(deploy, 'CONTROLLER', 'p'), patch.object(deploy, 'CONTROL_PERIOD_S', 0.1), \
                patch.object(deploy, 'send_policy_action', lambda ser, action: sent.append(1) or (0, 0)):
            controller = deploy.MotorController()
            controller.update(None, None, False, 0.0)
            controller.update(None, None, False, 5.0)   # camera stalled for 5 s
            for frame in range(1, 3):                   # the next two frames, 33 ms apart
                controller.update(None, None, False, 5.0 + frame / 30)
        self.assertEqual(len(sent), 2)


if __name__ == '__main__':
    unittest.main()
