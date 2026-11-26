"""
screen_utils.py
===============

Screen-size helpers shared by calibration_v2.py and (later) realtime_gaze.py,
so target display, saved labels and the gaze cursor all use ONE coordinate
system: PHYSICAL pixels of the primary monitor, origin at the top-left,
x to the right, y downwards.

Why this is needed on Windows
-----------------------------
With display scaling (e.g. 125%), a program that is not "DPI aware" is told
the screen is smaller than it really is (1920x1080 at 125% is reported as
1536x864), and Windows stretches its windows. The original calibration.py
used tkinter without DPI awareness, so its target_x/target_y labels are in
those scaled 1536x864 units. We make the process DPI aware BEFORE creating
any window, so OpenCV draws 1:1 on physical pixels.
"""

import sys


def enable_dpi_awareness() -> str:
    """Make this process DPI aware (Windows only). Call before any window
    is created. Returns a short description of the mode that was set."""
    if not sys.platform.startswith("win"):
        return "not-windows"
    import ctypes
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE (Windows 8.1+)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return "per-monitor"
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()  # Windows Vista+
        return "system"
    except Exception:
        return "unaware"


def get_screen_size() -> tuple[int, int]:
    """Return (width, height) of the primary monitor in pixels.
    Call enable_dpi_awareness() first to get PHYSICAL pixels on Windows."""
    if sys.platform.startswith("win"):
        import ctypes
        user32 = ctypes.windll.user32
        w, h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
        if w > 0 and h > 0:
            return int(w), int(h)
    import tkinter as tk  # fallback for other platforms
    root = tk.Tk()
    root.withdraw()
    w, h = root.winfo_screenwidth(), root.winfo_screenheight()
    root.destroy()
    return int(w), int(h)


def get_dpi_scale() -> float:
    """Windows display scale factor (1.0 = 100%, 1.25 = 125%), else 1.0."""
    if sys.platform.startswith("win"):
        try:
            import ctypes
            return ctypes.windll.user32.GetDpiForSystem() / 96.0
        except Exception:
            pass
    return 1.0
