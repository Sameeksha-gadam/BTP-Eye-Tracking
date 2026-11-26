"""Tests for the control-panel gaze direction indicator and gaze-position monitor
(realtime_gaze_tracking.GazeDirection / GazeMonitor / TrackingApp, used by eye_tracker_app).
These are display-only: they read the existing displayed gaze point and never change it.

    python -m unittest -v test_gaze_panel                      # logic tests
    $env:GAZE_TEST_GUI="1"; python -m unittest -v test_gaze_panel   # + real control panel (no camera)
"""
import math
import os
import time
import unittest

import gaze_runtime as gr
import realtime_gaze_tracking as rgt
from realtime_gaze_tracking import DIR_CENTER, DIR_DOWN, DIR_LEFT, DIR_RIGHT, DIR_UP

W, H = 1920, 1080
CX, CY = (W - 1) / 2, (H - 1) / 2
NAN = float("nan")


def feed(d, x, y, t0=0.0, seconds=0.5, dt=1 / 30):
    """Feed the same point for `seconds` at ~30 fps; returns (last direction, end time)."""
    t, out = t0, None
    while t < t0 + seconds:
        out = d.update(x, y, t)
        t += dt
    return out, t


class TestGazeDirection(unittest.TestCase):
    def test_five_directions_screen_regions(self):
        cases = {DIR_CENTER: (CX, CY), DIR_LEFT: (100, CY), DIR_RIGHT: (W - 100, CY),
                 DIR_UP: (CX, 50), DIR_DOWN: (CX, H - 50),
                 }
        for want, (x, y) in cases.items():
            self.assertEqual(feed(rgt.GazeDirection(W, H), x, y)[0], want, want)

    def test_corners_use_dominant_axis(self):
        # normalised offsets: (0.9, 0.5) -> horizontal dominates; (0.5, 0.9) -> vertical
        self.assertEqual(feed(rgt.GazeDirection(W, H), CX + 0.9 * CX, CY + 0.5 * CY)[0], DIR_RIGHT)
        self.assertEqual(feed(rgt.GazeDirection(W, H), CX - 0.5 * CX, CY - 0.9 * CY)[0], DIR_UP)

    def test_dwell_before_first_and_new_direction(self):
        d = rgt.GazeDirection(W, H)
        self.assertIsNone(d.update(100, CY, 0.0))            # not shown on the first frame
        self.assertIsNone(d.update(100, CY, 0.1))
        self.assertEqual(d.update(100, CY, 0.21), DIR_LEFT)  # after >= 0.2 s
        self.assertEqual(d.update(W - 100, CY, 0.3), DIR_LEFT)   # one frame elsewhere: no change
        self.assertEqual(d.update(100, CY, 0.33), DIR_LEFT)
        self.assertEqual(d.update(W - 100, CY, 0.4), DIR_LEFT)
        self.assertEqual(d.update(W - 100, CY, 0.5), DIR_LEFT)
        self.assertEqual(d.update(W - 100, CY, 0.61), DIR_RIGHT)

    def test_no_flicker_near_centre_boundary(self):
        """Gaze jittering +-40 px around the CENTER/RIGHT border must not flip the indicator."""
        d = rgt.GazeDirection(W, H)
        border = CX + 0.30 * CX                               # 1247 px
        feed(d, CX, CY)                                       # settled at CENTER
        seen, t = [], 1.0
        for i in range(300):                                  # 10 s
            seen.append(d.update(border + (40 if i % 2 else -40), CY, t))
            t += 1 / 30
        self.assertEqual(set(seen), {DIR_CENTER})
        # clearly to the right (beyond the hysteresis band) does switch, and then stays
        out, t = feed(d, CX + 0.45 * CX, CY, t)
        self.assertEqual(out, DIR_RIGHT)
        seen = [d.update(border + (40 if i % 2 else -40), CY, t + i / 30) for i in range(300)]
        self.assertEqual(set(seen), {DIR_RIGHT})

    def test_slow_drift_changes_once(self):
        d = rgt.GazeDirection(W, H)
        changes, prev = 0, None
        for i in range(300):                                  # 10 s sweep centre -> right edge, 30 fps
            x = CX + (W - 1 - CX) * i / 299 + (15 if i % 2 else -15)
            out = d.update(x, CY, i / 30)
            if out is not None and prev is not None and out != prev:
                changes += 1
            prev = out if out is not None else prev
        self.assertEqual(prev, DIR_RIGHT)
        self.assertEqual(changes, 1)                          # CENTER -> RIGHT exactly once

    def test_invalid_shows_nothing_and_long_gap_resets(self):
        d = rgt.GazeDirection(W, H)
        feed(d, 100, CY)
        self.assertEqual(d.current, DIR_LEFT)
        self.assertIsNone(d.invalid(0.6))                     # invalid frame -> no direction returned
        self.assertIsNone(d.update(NAN, CY, 0.62))            # NaN prediction -> no direction
        self.assertEqual(d.current, DIR_LEFT)                 # short blink keeps the state ...
        self.assertEqual(d.update(100, CY, 0.7), DIR_LEFT)    # ... so it returns immediately
        d.invalid(1.5)                                        # > 0.5 s without valid gaze
        self.assertIsNone(d.current)                          # forgotten: a stale direction never resumes
        self.assertIsNone(d.update(W - 100, CY, 1.6))
        self.assertEqual(feed(d, W - 100, CY, 1.6)[0], DIR_RIGHT)

    def test_offsets_are_clipped_and_symmetric(self):
        d = rgt.GazeDirection(W, H)
        self.assertEqual(d.offsets(0, 0), (-1.0, -1.0))
        self.assertEqual(d.offsets(W - 1, H - 1), (1.0, 1.0))
        self.assertEqual(d.offsets(-500, 5000), (-1.0, 1.0))
        self.assertEqual(d.offsets(CX, CY), (0.0, 0.0))


class TestMonitorMapping(unittest.TestCase):
    def make(self, w=320):
        m = rgt.GazeMonitor.__new__(rgt.GazeMonitor)        # mapping only, no window
        m.sw, m.sh, m.w = W, H, w
        m.h = round(w * H / W)
        return m

    def test_proportional_and_inside(self):
        m = self.make()
        self.assertEqual(m.h, 180)                            # 1920x1080 -> 320x180
        u, v = m.to_canvas(CX, CY)
        self.assertAlmostEqual(u, (m.w - 1) / 2, places=6)
        self.assertAlmostEqual(v, (m.h - 1) / 2, places=6)
        u, v = m.to_canvas(480, 810)                          # quarter / three-quarters
        self.assertAlmostEqual(u, 480 * 319 / 1919, places=6)
        self.assertAlmostEqual(v, 810 * 179 / 1079, places=6)
        r = m.R + 1
        for x, y in [(0, 0), (W - 1, H - 1), (-3000, 99999), (99999, -5)]:
            u, v = m.to_canvas(x, y)                          # dot stays fully inside
            self.assertTrue(r <= u <= m.w - 1 - r and r <= v <= m.h - 1 - r, (x, y, u, v))


class Worker:
    """Fake CameraWorker: a settable sample whose time advances like a live camera."""
    error = None
    camera_size = (1280, 720)

    def __init__(self):
        self.stopped = False
        self.set(600, 400)

    def set(self, x, y, status="tracking", valid=True):
        self.kw = dict(status=status, valid=valid, raw_x_px=x, raw_y_px=y, display_x_px=x, display_y_px=y,
                       latency_ms=15.0, model_ms=1.0)

    @property
    def latest(self):
        return gr.GazeSample(t=time.perf_counter(), **self.kw), 30.0

    def latest_frame(self, known_id=None):
        return None, 0, None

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
class TestPanelGUI(unittest.TestCase):
    def setUp(self):
        import eye_tracker_app as app
        import screen_utils
        screen_utils.enable_dpi_awareness()
        self.sw, self.sh = screen_utils.get_screen_size()
        tracker = gr.GazeTracker(gr.GazePredictor(), self.sw, self.sh)
        self.w = Worker()
        self.a = app.make_app_class()(self.w, tracker, self.sw, self.sh, False, None, None, model_label="test")
        self.addCleanup(self._close)

    def _close(self):
        try:
            self.a.quit()
        except Exception:
            pass

    def dot_centre(self):
        c = self.a.monitor.canvas
        x0, y0, x1, y1 = c.coords(self.a.monitor.dot)
        return (x0 + x1) / 2, (y0 + y1) / 2

    def test_direction_xy_and_dot_follow_prediction(self):
        a, w = self.a, self.w
        m = a.monitor
        for x, y, want in [(0.08 * self.sw, self.sh / 2, "LEFT"), (0.92 * self.sw, self.sh / 2, "RIGHT"),
                           (self.sw / 2, 0.08 * self.sh, "UP"), (self.sw / 2, 0.92 * self.sh, "DOWN"),
                           (self.sw / 2, self.sh / 2, "CENTER")]:
            w.set(x, y)
            pump(a)
            self.assertIn(want, a.dir_label.cget("text"))
            self.assertIn(f"X {x:5.0f} px", a.xy_label.cget("text"))
            self.assertEqual(m.canvas.itemcget(m.dot, "state"), "normal")
            u, v = m.to_canvas(x, y)
            du, dv = self.dot_centre()
            self.assertAlmostEqual(du, u, delta=0.6)
            self.assertAlmostEqual(dv, v, delta=0.6)
        # overlay marker still drawn at the same point (overlay unchanged)
        self.assertEqual(a.overlay.canvas.itemcget(a.overlay.dot, "state"), "normal")

    def test_invalid_tracking_shows_no_direction(self):
        a, w = self.a, self.w
        m = a.monitor
        w.set(0.92 * self.sw, self.sh / 2)
        pump(a)
        self.assertIn("RIGHT", a.dir_label.cget("text"))
        w.set(NAN, NAN, status="no_face", valid=False)
        pump(a, 0.2)
        txt = a.dir_label.cget("text")
        self.assertEqual(txt, "NO GAZE (NO FACE)")
        for d in ("LEFT", "RIGHT", "UP", "DOWN", "CENTER"):
            self.assertNotIn(d, txt)
        self.assertEqual(m.canvas.itemcget(m.dot, "state"), "hidden")
        self.assertEqual(m.canvas.itemcget(m.msg, "text"), "NO FACE")
        # blink with a held display point: no direction, grey held dot
        w.set(0.3 * self.sw, self.sh / 2, status="blink", valid=False)
        pump(a, 0.2)
        self.assertEqual(a.dir_label.cget("text"), "NO GAZE (BLINK)")
        self.assertEqual(m.state, "held")
        self.assertEqual(m.canvas.itemcget(m.dot, "fill"), rgt.COL_STALE)
        self.assertIn("(held)", a.xy_label.cget("text"))

    def test_pause_resume(self):
        a, w = self.a, self.w
        m = a.monitor
        w.set(0.08 * self.sw, self.sh / 2)
        pump(a)
        self.assertIn("LEFT", a.dir_label.cget("text"))
        a.toggle_pause()
        pump(a)
        self.assertEqual(a.dir_label.cget("text"), "PAUSED")
        self.assertEqual(m.canvas.itemcget(m.dot, "state"), "hidden")
        self.assertEqual(m.canvas.itemcget(m.msg, "text"), "PAUSED")
        self.assertEqual(a.overlay.canvas.itemcget(a.overlay.dot, "state"), "hidden")
        self.assertIn("PAUSED", a.status.cget("text"))
        w.set(0.92 * self.sw, self.sh / 2)                 # user looks elsewhere while paused
        a.toggle_pause()
        pump(a)
        self.assertIn("RIGHT", a.dir_label.cget("text"))   # fresh direction, not the pre-pause one
        self.assertEqual(m.canvas.itemcget(m.dot, "state"), "normal")
        self.assertIn("TRACKING", a.status.cget("text"))
        self.assertEqual(a.pause_btn.cget("text"), "Pause (P)")

    def test_layout_sizes_and_keys(self):
        a = self.a
        a.root.update_idletasks()
        self.assertEqual(a.preview.master.winfo_reqwidth(), 640)
        self.assertEqual(a.preview.master.winfo_reqheight(), 360)
        self.assertEqual(int(a.monitor.canvas.cget("width")), 320)
        self.assertEqual(int(a.monitor.canvas.cget("height")), round(320 * self.sh / self.sw))
        # panel fits on the screen
        self.assertLess(a.root.winfo_reqwidth(), self.sw)
        self.assertLess(a.root.winfo_reqheight(), self.sh - 60)
        # keyboard shortcuts still bound
        for k in ("p", "q", "<Escape>", "s", "r", "+", "-"):
            self.assertTrue(a.root.bind(k), k)


if __name__ == "__main__":
    unittest.main()
