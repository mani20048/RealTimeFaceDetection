
import cv2


class Camera:

    def __init__(self, camera_index=0):

        # Initialize webcam
        self.cap = cv2.VideoCapture(camera_index)

        # Check camera connection
        if not self.cap.isOpened():
            raise RuntimeError("Unable to access webcam")

        # Set webcam resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        print("Camera initialized successfully!")

    def get_frame(self):

        # Capture a frame
        ret, frame = self.cap.read()

        if not ret:
            return None

        print("Frame shape:", frame.shape)
        print("Data type:", frame.dtype)

        return frame

    def release(self):

        # Release webcam
        self.cap.release()
        cv2.destroyAllWindows()
