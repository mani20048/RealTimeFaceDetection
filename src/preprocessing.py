
import cv2


def preprocess_frame(frame):

    if frame is None:
        return None

    # Resize frame
    resized = cv2.resize(
        frame,
        (640, 480),
        interpolation=cv2.INTER_LINEAR
    )

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2RGB
    )

    return resized, rgb_frame
