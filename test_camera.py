
import cv2
from camera import Camera

# Initialize camera
camera = Camera()

while True:

    # Capture frame
    frame = camera.get_frame()

    if frame is None:
        print("Unable to capture frame")
        break

    # Display live video
    cv2.imshow("Real-Time Face Recognition", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release camera
camera.release()
