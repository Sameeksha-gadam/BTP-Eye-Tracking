"""
test_eye_features.py
====================

Phase 2 check for eye_features.py.

  python test_eye_features.py --selftest
      Offline maths checks with synthetic landmarks (no webcam needed).

  python test_eye_features.py
      Live webcam check. Shows the detected eye corners, eyelid points and
      iris centres, and prints feature values on screen. Press:
          q / ESC : quit and print a summary
          r       : reset the summary statistics
      Look LEFT/RIGHT/UP/DOWN while keeping your head still, and check that
      the eye features change as described in the README section of the
      Phase 2 notes.
"""

import argparse
import math
import sys
import time
from collections import Counter
from types import SimpleNamespace

import numpy as np

import eye_features as ef


# Offline self-test with synthetic landmarks

def _make_landmarks(img_w, img_h, iris_offset=(0.0, 0.0), lid_gap=20.0,
                    rotate_deg=0.0, scale=1.0, n_points=478):
    """
    Build a fake face: right eye corners at x=100/140, left eye corners at
    x=200/240 (pixels, y=200). Iris centres sit at each eye centre plus
    `iris_offset`. The whole face can be rotated and scaled about (170, 200).
    """
    pts = np.full((n_points, 2), [170.0, 220.0])  # other points near the face
    eyes = {"r": (100.0, 140.0), "l": (200.0, 240.0)}
    for side, (x1, x2) in eyes.items():
        e = ef.EYES[side]
        pts[e["corners"][0]] = (x1, 200)
        pts[e["corners"][1]] = (x2, 200)
        cx = (x1 + x2) / 2
        pts[e["lids"][0]] = (cx, 200 - lid_gap / 2)
        pts[e["lids"][1]] = (cx, 200 + lid_gap / 2)
        if n_points > max(e["iris"]):
            for idx in e["iris"]:
                pts[idx] = (cx + iris_offset[0], 200 + iris_offset[1])

    # Rotate and scale the whole face (simulates head roll or distance change).
    c = np.array([170.0, 200.0])
    t = math.radians(rotate_deg)
    rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    pts = (pts - c) @ rot.T * scale + c

    return [SimpleNamespace(x=p[0] / img_w, y=p[1] / img_h, z=0.0) for p in pts]


def _yaw_matrix(deg):
    t = math.radians(deg)
    m = np.eye(4)
    m[:3, :3] = [[math.cos(t), 0, math.sin(t)], [0, 1, 0],
                 [-math.sin(t), 0, math.cos(t)]]
    return m


def selftest():
    W, H = 640, 480
    shapes = [SimpleNamespace(category_name=n, score=0.1)
              for n in ef.GAZE_BLENDSHAPES]
    failures = 0

    def check(name, cond, detail=""):
        nonlocal failures
        print(("PASS  " if cond else "FAIL  ") + name + (f"   {detail}" if detail else ""))
        failures += 0 if cond else 1

    def run(**kw):
        return ef.extract_features(_make_landmarks(W, H, **kw), W, H,
                                   transform_matrix=np.eye(4), blendshapes=shapes)

    r = run()
    check("centred iris -> valid", r.valid, r.reason)
    check("centred iris -> h_ratio = 0.5", abs(r.features["r_h_ratio"] - 0.5) < 1e-9)
    check("centred iris -> v_axis = 0", abs(r.features["r_v_axis"]) < 1e-9)
    check("centred iris -> v_lid = 0.5", abs(r.features["r_v_lid"] - 0.5) < 1e-9)
    check("openness = 20/40 = 0.5", abs(r.features["r_openness"] - 0.5) < 1e-9)
    check("all features present", set(ef.ALL_FEATURE_NAMES) <= set(r.features))

    r = run(iris_offset=(10, 0))
    check("iris +10px right -> h_ratio = 0.75",
          abs(r.features["r_h_ratio"] - 0.75) < 1e-9, f"{r.features['r_h_ratio']:.4f}")
    r = run(iris_offset=(0, 4))
    check("iris +4px down -> v_axis = 0.1, v_lid = 0.7",
          abs(r.features["r_v_axis"] - 0.1) < 1e-9 and abs(r.features["r_v_lid"] - 0.7) < 1e-9)

    # _make_landmarks rotates/scales the WHOLE face, iris included, so the
    # same eye-in-head offset must give identical eye features.
    base = run(iris_offset=(6, 3)).features
    rolled = run(iris_offset=(6, 3), rotate_deg=15).features
    check("eye features invariant to head roll",
          all(abs(base[k] - rolled[k]) < 1e-6 for k in ef.FEATURE_GROUPS["eye"]))

    closer = run(iris_offset=(6, 3), scale=2.0).features
    check("eye features invariant to camera distance (scale x2)",
          all(abs(base[k] - closer[k]) < 1e-6 for k in ef.FEATURE_GROUPS["eye"]))
    check("face_scale doubles when face is 2x larger",
          abs(closer["face_scale"] / base["face_scale"] - 2.0) < 1e-6)

    r = run(lid_gap=2)
    check("closed eye -> rejected as blink", (not r.valid) and r.reason == "blink", r.reason)

    lm = _make_landmarks(W, H, n_points=468)
    r = ef.extract_features(lm, W, H)
    check("468 landmarks -> no_iris_landmarks", r.reason == "no_iris_landmarks", r.reason)
    check("no face -> no_face", ef.extract_features([], W, H).reason == "no_face")

    r = ef.extract_features(_make_landmarks(W, H), W, H, transform_matrix=None,
                            blendshapes=shapes)
    check("missing head pose -> rejected (non_finite)",
          (not r.valid) and r.reason.startswith("non_finite"), r.reason)

    yaw, pitch, roll = ef._head_pose_from_matrix(_yaw_matrix(30))
    check("head pose: 30 deg yaw matrix -> |yaw| = 30, pitch = roll = 0",
          abs(abs(yaw) - 30) < 1e-6 and abs(pitch) < 1e-6 and abs(roll) < 1e-6,
          f"yaw={yaw:.2f} pitch={pitch:.2f} roll={roll:.2f}")

    print(f"\n{'ALL TESTS PASSED' if failures == 0 else f'{failures} TEST(S) FAILED'}")
    return failures == 0


# Live webcam check

def _draw(frame, result):
    """Draw eye corners, eyelid points and iris centres on the RAW frame."""
    import cv2
    for geo in result.debug.get("eyes", {}).values():
        for p in (geo["c1"], geo["c2"]):
            cv2.circle(frame, tuple(int(v) for v in p), 3, (0, 255, 255), -1)  # yellow corners
        for p in geo["lids"]:
            cv2.circle(frame, tuple(int(v) for v in p), 3, (255, 0, 255), -1)  # magenta lids
        cv2.circle(frame, tuple(int(v) for v in geo["iris"]), 3, (0, 0, 255), -1)  # red iris
        cv2.line(frame, tuple(int(v) for v in geo["c1"]),
                 tuple(int(v) for v in geo["c2"]), (0, 255, 0), 1)


def live(camera_index):
    import cv2

    cap = ef.open_camera(camera_index)
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened: {fw}x{fh}")

    reasons, rows = Counter(), []
    blend_names_seen = None
    t0, frames = time.perf_counter(), 0
    show_names = ["r_h_ratio", "l_h_ratio", "r_v_axis", "l_v_axis",
                  "r_v_lid", "l_v_lid", "r_openness", "l_openness",
                  "head_yaw", "head_pitch", "head_roll", "face_scale"]

    try:
        with ef.FaceFeatureProcessor() as proc:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    print("Webcam read failed - stopping.")
                    break
                frames += 1

                result = proc.process(frame)        # RAW frame, not mirrored
                reasons[result.reason.split(":")[0]] += 1
                if result.valid:
                    rows.append(result.vector(ef.ALL_FEATURE_NAMES))
                if blend_names_seen is None and result.features:
                    blend_names_seen = [n for n in ef.GAZE_BLENDSHAPES
                                        if math.isfinite(result.features.get(f"bs_{n}", float("nan")))]

                _draw(frame, result)
                view = cv2.flip(frame, 1)            # mirror ONLY for display
                colour = (0, 255, 0) if result.valid else (0, 0, 255)
                cv2.putText(view, f"status: {result.reason}", (10, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
                for i, n in enumerate(show_names):
                    v = result.features.get(n)
                    if v is not None:
                        cv2.putText(view, f"{n:>11}: {v:8.3f}", (10, 50 + 20 * i),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                fps = frames / max(time.perf_counter() - t0, 1e-6)
                cv2.putText(view, f"FPS {fps:.1f}  valid {len(rows)}/{frames}",
                            (10, view.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 0), 2)
                cv2.imshow("Eye feature test (mirrored view)  q=quit r=reset", view)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    reasons.clear(); rows.clear(); frames = 0; t0 = time.perf_counter()
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Summary
    print("\n===== SUMMARY =====")
    print(f"Frames processed : {frames}")
    print(f"Valid frames     : {len(rows)} ({100 * len(rows) / max(frames, 1):.1f}%)")
    print("Frame status counts:", dict(reasons))
    print("Gaze blendshapes found:", blend_names_seen)
    if rows:
        arr = np.vstack(rows)
        print(f"\n{'feature':<22}{'mean':>10}{'std':>10}{'min':>10}{'max':>10}")
        for j, n in enumerate(ef.ALL_FEATURE_NAMES):
            c = arr[:, j]
            print(f"{n:<22}{c.mean():>10.4f}{c.std():>10.4f}{c.min():>10.4f}{c.max():>10.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selftest", action="store_true", help="offline maths checks")
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    args = parser.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)
    live(args.camera)
