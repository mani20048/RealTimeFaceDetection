
import os
os.environ["OPENCV_FORCE_DNN_ENGINE"] = "4"

import cv2

from src.camera import Camera
from src.preprocessing import preprocess_frame
from src.face_detector import load_face_detector, detect_faces
from src.face_aligner import load_face_recognizer, align_face
from src.feature_extractor import extract_features


camera = Camera()

detector = load_face_detector()

recognizer = load_face_recognizer()

print("Starting feature extraction...")


while True:

    frame = camera.get_frame()

    if frame is None:
        break

    processed_frame, _ = preprocess_frame(frame)

    faces = detect_faces(processed_frame, detector)

    if faces is not None and len(faces) > 0:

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

        print("Embedding shape:", embedding.shape)
        print("Embedding dimensions:", len(embedding))
        print("First 10 values:", embedding[:10])

        cv2.imshow("Aligned Face", aligned_face)

    cv2.imshow("Face Feature Extraction", processed_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


camera.release()
