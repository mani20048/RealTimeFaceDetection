
import cv2

from src.camera import Camera
from src.preprocessing import preprocess_frame


camera = Camera()

while True:

    frame = camera.get_frame()

    if frame is None:
        break

    # Preprocess captured frame
    bgr_frame, rgb_frame = preprocess_frame(frame)

    # Display original and processed frames
    cv2.imshow("Original Frame", frame)

    cv2.imshow("Processed Frame", bgr_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
