import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "hand_landmarker.task"
mp_hands = vision.HandLandmarksConnections
mp_drawing = vision.drawing_utils
mp_drawing_styles = vision.drawing_styles


def count_fingers_up(landmarks) -> int:
    # tip ids: thumb =4, index=8 middles=12 ring=16, pinky = 20
    # Comparing y-coordinates (smaller y = higher on screen) the top edge of an image is y = 0.0 and the bottom edge is y = 1.0, so moving up makes y smaller
    fingers = 0
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        if landmarks[tip].y < landmarks[pip].y:
            fingers += 1
    return fingers


def is_pinching(landmarks, threshold: float = 0.05) -> bool:
    thumb = landmarks[4]
    index = landmarks[8]
    dx = thumb.x - index.x
    dy = thumb.y - index.y

    return (dx * dx + dy * dy) ** 0.5 < threshold


def main() -> None:
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,  # Requires at least 60% certainty before accepting that it spotted
        min_hand_presence_confidence=0.6,  # Requires at least 60% certainty before accepting that it spotted
        min_tracking_confidence=0.6,  # Requires 60% certainty to keep following the hand from the previous frame; if confidence drops below that, it resets and re-detects from scratch.
    )
    cap = cv2.VideoCapture(0)  # Opens your default webcam
    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH, 640
    )  # Asks the webcam for frames 640 pixels wide to keep CPU usage light.
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam"
        )  # Checks if Windows or another app prevented OpenCV from grabbing the camera.
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start_time = time.monotonic()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame - cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.monotonic() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            status = "No hand"
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                mp_drawing.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style(),
                )

                if is_pinching(hand):
                    status = "PINCH"
                else:
                    up = count_fingers_up(hand)
                    status = f"Fingers up: {up}"
            cv2.putText(
                frame,
                status,
                (16, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("MediaPipe Hand Tracker (q to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
