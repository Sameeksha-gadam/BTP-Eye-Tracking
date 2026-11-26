
import cv2
import mediapipe as mp
import csv
import tkinter as tk

root = tk.Tk()
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
root.destroy()

targets = [
    (0.1, 0.1), (0.5, 0.1), (0.9, 0.1),
    (0.1, 0.5), (0.5, 0.5), (0.9, 0.5),
    (0.1, 0.9), (0.5, 0.9), (0.9, 0.9)
]

targets = [
    (int(x * screen_width), int(y * screen_height))
    for x, y in targets
]

landmarker_class = mp.tasks.vision.FaceLandmarker
options = mp.tasks.vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(
        model_asset_path="face_landmarker.task"
    ),
    running_mode=mp.tasks.vision.RunningMode.VIDEO
)

cap = cv2.VideoCapture(0)
cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "Calibration",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)
cv2.namedWindow("Webcam", cv2.WINDOW_NORMAL)

rows = []
target_index = 0
collecting = False
sample_count = 0
frame_number = 0
samples_per_target = 30

with landmarker_class.create_from_options(options) as landmarker:
    while cap.isOpened() and target_index < len(targets):
        success, frame = cap.read()

        if not success:
            break

        frame_number += 1
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        timestamp = frame_number * 33
        result = landmarker.detect_for_video(mp_image, timestamp)

        centers = []

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]

            if len(landmarks) >= 478:
                for start in (468, 473):
                    points = landmarks[start:start + 5]

                    cx = sum(p.x for p in points) / 5
                    cy = sum(p.y for p in points) / 5

                    centers.append((
                        int(cx * frame.shape[1]),
                        int(cy * frame.shape[0])
                    ))

        preview = frame.copy()

        for cx, cy in centers:
            cv2.circle(preview, (cx, cy), 5, (0, 0, 255), -1)

        cv2.imshow("Webcam", preview)

        screen = __import__("numpy").zeros(
            (screen_height, screen_width, 3),
            dtype="uint8"
        )

        tx, ty = targets[target_index]

        cv2.circle(screen, (tx, ty), 14, (0, 255, 0), -1)
        cv2.putText(
            screen,
            f"Target {target_index + 1}/9",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )

        message = (
            "Collecting samples..."
            if collecting
            else "Look at the dot and press SPACE"
        )

        cv2.putText(
            screen,
            message,
            (30, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow("Calibration", screen)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if key == ord(" ") and not collecting:
            collecting = True
            sample_count = 0

        if collecting and len(centers) == 2:
            rows.append([
                target_index + 1,
                centers[0][0],
                centers[0][1],
                centers[1][0],
                centers[1][1],
                tx,
                ty
            ])

            sample_count += 1

            if sample_count >= samples_per_target:
                target_index += 1
                collecting = False

if rows:
    with open("calibration_data.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "target_id",
            "iris1_x",
            "iris1_y",
            "iris2_x",
            "iris2_y",
            "target_x",
            "target_y"
        ])

        writer.writerows(rows)

    print("Calibration data saved to calibration_data.csv")
    print("Total samples:", len(rows))
else:
    print("No calibration samples collected.")

cap.release()
cv2.destroyAllWindows()
