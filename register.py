
import os
os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

import cv2
import numpy as np

from src.camera import Camera
from src.preprocessing import preprocess_frame
from src.face_detector import load_face_detector, detect_faces
from src.face_aligner import load_face_recognizer, align_face
from src.feature_extractor import extract_features
from src.database import save_embedding


name = input("Enter person's name: ").strip()

if not name:
    raise ValueError("Name cannot be empty")

camera = Camera()

detector = load_face_detector()

recognizer = load_face_recognizer()

embeddings = []

TARGET_SAMPLES = 30

print("Registration started...")
print("Look at the camera and move your face slightly.")


while len(embeddings) < TARGET_SAMPLES:

    frame = camera.get_frame()

    if frame is None:
        break

    processed_frame, _ = preprocess_frame(frame)

    faces = detect_faces(processed_frame, detector)

    if faces is not None and len(faces) == 1:

        face = faces[0]

        aligned_face = align_face(
            processed_frame,
            face,
            recognizer
        )

        embedding = extract_features(
            aligned_face,
            recognizer
        )

        embeddings.append(embedding)

        cv2.imshow("Captured Face", aligned_face)

    count = len(embeddings)

    cv2.putText(
        processed_frame,
        f"Samples: {count}/{TARGET_SAMPLES}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Face Registration", processed_frame)

    if cv2.waitKey(100) & 0xFF == ord('q'):
        break


camera.release()


if len(embeddings) == TARGET_SAMPLES:

    # Calculate average embedding
    save_embedding(name, embeddings)

else:
    print("Registration incomplete. No embedding saved.")
