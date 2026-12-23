
import os
os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

import cv2

from src.camera import Camera
from src.preprocessing import preprocess_frame
from src.face_detector import load_face_detector, detect_faces
from src.face_aligner import load_face_recognizer, align_face
from src.feature_extractor import extract_features
from src.database import load_embeddings
from src.face_matcher import recognize_face


camera = Camera()

detector = load_face_detector()

recognizer = load_face_recognizer()

database = load_embeddings()

if not database:
    raise RuntimeError("No registered faces found. Run register.py first.")

print("Registered persons:", list(database.keys()))

print("Starting face recognition...")


while True:

    frame = camera.get_frame()

    if frame is None:
        break

    processed_frame, _ = preprocess_frame(frame)

    faces = detect_faces(processed_frame, detector)

    if faces is not None:

        for face in faces:

            x, y, w, h = face[:4].astype(int)

            aligned_face = align_face(
                processed_frame,
                face,
                recognizer
            )

            query_embedding = extract_features(
                aligned_face,
                recognizer
            )

            name, similarity = recognize_face(
                query_embedding,
                database
            )

            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

            cv2.rectangle(
                processed_frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            cv2.putText(
                processed_frame,
                f"{name}: {similarity:.2f}",
                (x, max(y - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    cv2.imshow("Real-Time Face Recognition", processed_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


camera.release()
