
import cv2
import csv
import mediapipe as mp

FaceLandmarker = mp.tasks.vision.FaceLandmarker

csv_file = open("iris_coordinates.csv", "w", newline="")
writer = csv.writer(csv_file)

writer.writerow([
    "frame",
    "iris1_x", "iris1_y",
    "iris2_x", "iris2_y"
])

frame_number = 0

try:
    with FaceLandmarker.create_from_model_path(
        "face_landmarker.task"
    ) as landmarker:

        cap = cv2.VideoCapture(0)

        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        try:
            while True:
                success, frame = cap.read()

                if not success:
                    print("Failed to read webcam")
                    break

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                result = landmarker.detect(mp_image)

                height, width = frame.shape[:2]
                iris_centers = []

                for face_landmarks in result.face_landmarks:

                    for landmark in face_landmarks:
                        x = int(landmark.x * width)
                        y = int(landmark.y * height)

                        cv2.circle(
                            frame,
                            (x, y),
                            1,
                            (0, 255, 0),
                            -1
                        )

                    if len(face_landmarks) >= 478:
                        iris_groups = [
                            range(468, 473),
                            range(473, 478)
                        ]

                        for indices in iris_groups:
                            points = []

                            for i in indices:
                                x = int(
                                    face_landmarks[i].x * width
                                )
                                y = int(
                                    face_landmarks[i].y * height
                                )

                                points.append((x, y))

                                cv2.circle(
                                    frame,
                                    (x, y),
                                    2,
                                    (255, 0, 0),
                                    -1
                                )

                            center_x = sum(
                                p[0] for p in points
                            ) // len(points)

                            center_y = sum(
                                p[1] for p in points
                            ) // len(points)

                            iris_centers.append(
                                (center_x, center_y)
                            )

                            cv2.circle(
                                frame,
                                (center_x, center_y),
                                5,
                                (0, 0, 255),
                                -1
                            )

                    else:
                        print(
                            "Iris landmarks unavailable:",
                            len(face_landmarks)
                        )

                if len(iris_centers) == 2:
                    writer.writerow([
                        frame_number,
                        iris_centers[0][0],
                        iris_centers[0][1],
                        iris_centers[1][0],
                        iris_centers[1][1]
                    ])

                    print(
                        "Frame:", frame_number,
                        "Iris centers:", iris_centers
                    )

                frame_number += 1

                cv2.imshow("Iris Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

finally:
    csv_file.close()
