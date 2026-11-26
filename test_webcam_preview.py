"""Tests for the live webcam preview in the control panel (realtime_gaze_tracking.TrackingApp,
inherited by eye_tracker_app's FinalTrackingApp). No camera is used: a fake worker produces
synthetic frames. The GUI tests open the real control panel + transparent overlay briefly
(opt-in like the other GUI tests):

    python -m unittest -v test_webcam_preview                 # frame-buffer tests only
    $env:GAZE_TEST_GUI="1"; python -m unittest -v test_webcam_preview
"""
import os
import threading
import time
import unittest

import numpy as np

import gaze_runtime as gr
import realtime_gaze_tracking as rgt


class TestCameraWorkerFrameBuffer(unittest.TestCase):
    """latest_frame() without starting the thread or opening a camera."""

    def setUp(self):
        self.w = rgt.CameraWorker(tracker=None)

    def test_empty_before_first_frame(self):
        frame, fid, age = self.w.latest_frame()
        self.assertIsNone(frame)
        self.assertEqual(fid, 0)
        self.assertIsNone(age)

    def test_returns_copy_and_skips_known_frame(self):
        f = np.full((720, 1280, 3), 7, np.uint8)
        self.w._publish_frame(f, time.perf_counter())
        got, fid, age = self.w.latest_frame()
        self.assertEqual(fid, 1)
        self.assertTrue(np.array_equal(got, f))
        self.assertIsNot(got, f)                       # a copy: the GUI cannot touch the worker's frame
        got[:] = 0
        self.assertEqual(int(f[0, 0, 0]), 7)
        self.assertLess(age, 1.0)
        again, fid2, _ = self.w.latest_frame(known_id=fid)
        self.assertIsNone(again)                       # unchanged frame is not copied again
        self.assertEqual(fid2, fid)

    def test_concurrent_publish_and_read(self):
        stop = threading.Event()

        def producer():
            i = 0
            while not stop.is_set():
                self.w._publish_frame(np.full((48, 64, 3), i % 256, np.uint8), time.perf_counter())
                i += 1

        th = threading.Thread(target=producer)
        th.start()
        try:
            for _ in range(2000):
                fr, _, _ = self.w.latest_frame()
                if fr is not None:                     # every frame read is one whole published frame
                    self.assertEqual(fr.min(), fr.max())
        finally:
            stop.set()
            th.join()


class FakeWorker:
    """Behaves like CameraWorker for the GUI: latest sample + latest_frame()."""
    error = None
    camera_size = (1280, 720)

    def __init__(self, shape=(720, 1280, 3)):
        self.sample = gr.GazeSample(t=0.0, status="tracking", valid=True, raw_x_px=600, raw_y_px=400,
                                    display_x_px=600.0, display_y_px=400.0, latency_ms=15.0, model_ms=1.0)
        self.shape, self.fid, self.t, self.producing, self.stopped = shape, 0, None, True, False
        self.copies = 0

    @property
    def latest(self):
        return self.sample, 30.0

    def latest_frame(self, known_id=None):
        if self.producing:                             # a new frame on every call
            self.fid += 1
            self.t = time.perf_counter()
        age = None if self.t is None else time.perf_counter() - self.t
        if self.fid == 0 or self.fid == known_id:
            return None, self.fid, age
        self.copies += 1
        f = np.zeros(self.shape, np.uint8)
        f[:, : self.shape[1] // 2] = (255, 0, 0)       # BGR blue on the LEFT of the raw frame
        return f, self.fid, age

    def is_alive(self):
        return not self.stopped

    def stop(self):
        self.stopped = True

    def join(self, timeout=None):
        pass


def pump(a, seconds=0.4):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        a.root.update()
        time.sleep(0.01)


@unittest.skipUnless(os.environ.get("GAZE_TEST_GUI") == "1", "set GAZE_TEST_GUI=1 to run")
class TestPreviewGUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import screen_utils
        screen_utils.enable_dpi_awareness()
        cls.sw, cls.sh = screen_utils.get_screen_size()
        cls.tracker = gr.GazeTracker(gr.GazePredictor(), cls.sw, cls.sh)

    def make(self, worker):
        import eye_tracker_app as app
        App = app.make_app_class()
        a = App(worker, self.tracker, self.sw, self.sh, False, None, None, model_label="test")
        self.addCleanup(self._close, a)
        return a

    @staticmethod
    def _close(a):
        try:
            a.quit()
        except Exception:                              # already closed by the test
            pass

    def test_preview_shows_frames_reuses_one_image_and_survives_pause(self):
        w = FakeWorker()
        a = self.make(w)
        pump(a)
        self.assertIsNotNone(a._photo)
        self.assertEqual((a._photo.width(), a._photo.height()), (640, 360))   # 1280x720 shown whole inside 640x360
        photo = a._photo
        n1 = a._preview_id
        pump(a)
        self.assertGreater(a._preview_id, n1)          # keeps refreshing
        self.assertIs(a._photo, photo)                 # same PhotoImage, updated in place (no leak)
        self.assertEqual(a.preview.cget("text"), "")
        rate = w.copies / 0.8                           # ~25 fps refresh, not the 15 ms gaze tick
        self.assertTrue(10 <= rate <= 35, rate)
        # mirrored for display: the raw-left blue half appears on the RIGHT, as RGB (0, 0, 255)
        self.assertEqual(tuple(int(v) for v in a._photo._PhotoImage__photo.get(600, 180)), (0, 0, 255))
        self.assertEqual(tuple(int(v) for v in a._photo._PhotoImage__photo.get(20, 180)), (0, 0, 0))
        # pause: gaze marker hidden, preview continues; resume: preview still updating
        a.toggle_pause()
        pump(a)
        self.assertEqual(a.overlay.canvas.itemcget(a.overlay.dot, "state"), "hidden")
        n2 = a._preview_id
        pump(a)
        self.assertGreater(a._preview_id, n2)
        a.toggle_pause()
        n3 = a._preview_id
        pump(a)
        self.assertGreater(a._preview_id, n3)
        self.assertEqual(a.overlay.canvas.itemcget(a.overlay.dot, "state"), "normal")
        self.assertIn("TRACKING", a.status.cget("text"))
        a.quit()
        self.assertTrue(w.stopped)

    def test_frame_unavailable_then_back(self):
        w = FakeWorker()
        w.producing = False                            # camera not delivering yet
        a = self.make(w)
        pump(a, 0.3)
        self.assertEqual(a.preview.cget("text"), "Waiting for camera...")
        self.assertIsNone(a._photo)
        w.producing = True
        pump(a, 0.3)
        self.assertEqual(a.preview.cget("text"), "")
        w.producing = False                            # frames stop (e.g. webcam unplugged)
        pump(a, 1.3)
        self.assertEqual(a.preview.cget("text"), "No camera frame")
        self.assertIsNotNone(a._photo)                 # last image kept underneath the message
        w.producing = True
        pump(a, 0.3)
        self.assertEqual(a.preview.cget("text"), "")

    def test_4_3_camera_and_worker_without_frames(self):
        a = self.make(FakeWorker(shape=(480, 640, 3)))
        pump(a)
        self.assertEqual((a._photo.width(), a._photo.height()), (480, 360))   # 4:3 fits by height, no crop
        a.quit()

        class NoFrames(FakeWorker):
            latest_frame = None
        w = NoFrames()
        b = self.make(w)
        pump(b)                                        # no crash, tracking panel still works
        self.assertIsNone(b._photo)
        self.assertIn("TRACKING", b.status.cget("text"))


if __name__ == "__main__":
    unittest.main()
