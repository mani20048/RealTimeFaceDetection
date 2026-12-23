
import os
os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

import cv2

from src.camera import Camera
from src.preprocessing import preprocess_frame
from src.face_detector import load_face_detector, detect_faces
from src.face_aligner import load_face_recognizer, align_face


camera = Camera()

detector = load_face_detector()

recognizer = load_face_recognizer()

print("Starting face alignment...")


while True:

    frame = camera.get_frame()

    if frame is None:
        print("Frame capture failed")
        break

    processed_frame, _ = preprocess_frame(frame)

    faces = detect_faces(processed_frame, detector)

    if faces is not None and len(faces) > 0:

        # Select the first detected face
        face = faces[0]

        # Align and crop the face
        aligned_face = align_face(
            processed_frame,
            face,
            recognizer
        )

        # Draw rectangle around original face
        x, y, w, h = face[:4].astype(int)

        cv2.rectangle(
            processed_frame,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

        cv2.imshow("Original Face", processed_frame)

        cv2.imshow("Aligned Face", aligned_face)

        print("Aligned face shape:", aligned_face.shape)

    else:

        cv2.imshow("Original Face", processed_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


camera.release()
