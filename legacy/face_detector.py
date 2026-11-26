import cv2
import mediapipe as mp

FaceDetector = mp.tasks.vision.FaceDetector

with FaceDetector.create_from_model_path(
    "blaze_face_short_range.tflite"
) as detector:

    cap = cv2.VideoCapture(0)

    while True:

        # Get a frame from webcam
        success, frame = cap.read()

        if not success:
            print("Failed to read webcam")
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Convert to MediaPipe Image
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect faces
        result = detector.detect(mp_image)

        # Draw bounding boxes
        for detection in result.detections:

            bounding_box = detection.bounding_box

            x = bounding_box.origin_x
            y = bounding_box.origin_y
            width = bounding_box.width
            height = bounding_box.height

            cv2.rectangle(
                frame,
                (x, y),
                (x + width, y + height),
                (0, 255, 0),
                2
            )

        # Display webcam
        cv2.imshow("Live Face Detection", frame)

        # Press q to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()