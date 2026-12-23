
import os

os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

import cv2

from src.camera import Camera
from src.preprocessing import preprocess_frame
from src.face_detector import load_face_detector, detect_faces


camera = Camera()
detector = load_face_detector()

print("Starting face detection...")


while True:

    frame = camera.get_frame()

    if frame is None:
        print("Frame capture failed")
        break

    processed_frame, _ = preprocess_frame(frame)

    faces = detect_faces(processed_frame, detector)

    if faces is not None and len(faces) > 0:

        print("Faces detected:", len(faces))

        for face in faces:

            x, y, w, h = face[:4].astype(int)
            confidence = float(face[-1])

            print("Confidence:", confidence)

            cv2.rectangle(
                processed_frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            landmarks = face[4:14].astype(int).reshape(5, 2)

            for px, py in landmarks:
                cv2.circle(
                    processed_frame,
                    (px, py),
                    3,
                    (0, 0, 255),
                    -1
                )

            cv2.putText(
                processed_frame,
                f"Face: {confidence:.2f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    else:

        print("No face detected")

    cv2.imshow("YuNet Face Detection", processed_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


camera.release()
