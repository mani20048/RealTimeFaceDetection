
import cv2
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "face_detection_yunet_2026may.onnx"


def load_face_detector():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    detector = cv2.FaceDetectorYN.create(
        str(MODEL_PATH),
        "",
        (640, 480),
        0.6,       # Confidence threshold
        0.3,       # NMS threshold
        5000
    )

    print("YuNet model loaded successfully!")

    return detector


def detect_faces(frame, detector):

    height, width = frame.shape[:2]

    detector.setInputSize((width, height))

    _, faces = detector.detect(frame)

    return faces
