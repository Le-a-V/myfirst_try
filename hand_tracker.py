import cv2
import mediapipe as mp
import numpy as np
from collections import deque

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


class HandTracker:
    def __init__(self, max_hands=1, history=5):
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=max_hands,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.prev_fingertips = None
        self.fingertip_velocity = np.zeros(2)

        self.smoothed_center = None
        self.smoothed_depth = None
        self.ema_alpha = 0.3

    def read_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None, None
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self.hands.process(rgb)
        rgb.flags.writeable = True
        return frame, results

    def count_fingers(self, landmarks, handedness):
        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]
        count = 0
        is_right = handedness == "Right"

        for i in range(5):
            tip_y = landmarks[tips[i]].y
            pip_y = landmarks[pips[i]].y

            if i == 0:
                tip_x = landmarks[tips[i]].x
                pip_x = landmarks[pips[i]].x
                if is_right:
                    if tip_x < pip_x:
                        count += 1
                else:
                    if tip_x > pip_x:
                        count += 1
            else:
                if tip_y < pip_y:
                    count += 1
        return count

    def get_hand_center(self, landmarks):
        wrist = np.array([landmarks[0].x, landmarks[0].y])
        middle_mcp = np.array([landmarks[9].x, landmarks[9].y])
        return (wrist + middle_mcp) / 2.0

    def get_hand_depth(self, landmarks):
        wrist = np.array([landmarks[0].x, landmarks[0].y])
        middle_mcp = np.array([landmarks[9].x, landmarks[9].y])
        palm_size = np.linalg.norm(wrist - middle_mcp)
        depth = 1.0 / (palm_size + 0.001)
        return depth

    def get_fingertip_direction(self, landmarks):
        idx_tip = np.array([landmarks[8].x, landmarks[8].y])
        mid_tip = np.array([landmarks[12].x, landmarks[12].y])
        direction = mid_tip - idx_tip
        length = np.linalg.norm(direction)
        if length < 0.001:
            return np.array([0.0, -1.0])
        return direction / length

    def get_fingertip_midpoint(self, landmarks):
        idx_tip = np.array([landmarks[8].x, landmarks[8].y])
        mid_tip = np.array([landmarks[12].x, landmarks[12].y])
        return (idx_tip + mid_tip) / 2.0

    def get_palm_orientation(self, landmarks):
        wrist = np.array([landmarks[0].x, landmarks[0].y, landmarks[0].z])
        middle_mcp = np.array([landmarks[9].x, landmarks[9].y, landmarks[9].z])
        palm_vec = middle_mcp - wrist
        norm = np.linalg.norm(palm_vec)
        if norm < 0.001:
            return np.array([0.0, -1.0, 0.0])
        return palm_vec / norm

    def process(self):
        frame, results = self.read_frame()
        if results is None:
            return None

        info = {
            "hand_detected": False,
            "finger_count": 0,
            "hand_center": np.array([0.5, 0.5]),
            "depth": 1.0,
            "palm_dir": np.array([0.0, -1.0, 0.0]),
            "fingertip_dir": np.array([0.0, -1.0]),
            "fingertip_mid": np.array([0.5, 0.5]),
            "fingertip_velocity": np.zeros(2),
            "landmarks": None,
        }

        if results.multi_hand_landmarks:
            info["hand_detected"] = True
            landmarks = results.multi_hand_landmarks[0]
            handedness = results.multi_handedness[0].classification[0].label

            info["finger_count"] = self.count_fingers(landmarks.landmark, handedness)
            info["hand_center"] = self.get_hand_center(landmarks.landmark)
            info["depth"] = self.get_hand_depth(landmarks.landmark)
            info["palm_dir"] = self.get_palm_orientation(landmarks.landmark)
            info["landmarks"] = landmarks

            if info["finger_count"] >= 2:
                info["fingertip_dir"] = self.get_fingertip_direction(landmarks.landmark)
                info["fingertip_mid"] = self.get_fingertip_midpoint(landmarks.landmark)

                if self.prev_fingertips is not None:
                    info["fingertip_velocity"] = (
                        info["fingertip_mid"] - self.prev_fingertips
                    )
                self.prev_fingertips = info["fingertip_mid"].copy()
            else:
                self.prev_fingertips = None

            if self.smoothed_center is None:
                self.smoothed_center = info["hand_center"].copy()
                self.smoothed_depth = info["depth"]
            else:
                self.smoothed_center = (
                    self.ema_alpha * info["hand_center"]
                    + (1 - self.ema_alpha) * self.smoothed_center
                )
                self.smoothed_depth = (
                    self.ema_alpha * info["depth"]
                    + (1 - self.ema_alpha) * self.smoothed_depth
                )

            info["smoothed_center"] = self.smoothed_center
            info["smoothed_depth"] = self.smoothed_depth

        return info, frame

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
