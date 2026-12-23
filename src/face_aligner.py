
from pathlib import Path
import cv2


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "face_recognition_sface_2021dec.onnx"


def load_face_recognizer():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"SFace model not found: {MODEL_PATH}")

    recognizer = cv2.FaceRecognizerSF.create(
        str(MODEL_PATH),
        ""
    )

    print("SFace model loaded successfully!")

    return recognizer


def align_face(frame, face, recognizer):

    aligned_face = recognizer.alignCrop(
        frame,
        face
    )

    return aligned_face
