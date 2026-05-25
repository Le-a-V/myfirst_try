import cv2
import numpy as np
import os
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions, RunningMode
from mediapipe import Image, ImageFormat


_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")


class HandTracker:
    def __init__(self, max_hands=1):
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.7,
            min_hand_presence_confidence=0.7,
            min_tracking_confidence=0.7,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self.prev_fingertips = None
        self.smoothed_center = None
        self.smoothed_depth = None
        self.ema_alpha = 0.3
        self.timestamp_ms = 0

    def read_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        frame = cv2.flip(frame, 1)
        return frame

    def count_fingers(self, landmarks, handedness):
        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]
        mcp = [2, 5, 9, 13, 17]
        count = 0
        is_right = handedness == "Right"

        for i in range(5):
            tip = np.array([landmarks[tips[i]].x, landmarks[tips[i]].y, landmarks[tips[i]].z])
            pip = np.array([landmarks[pips[i]].x, landmarks[pips[i]].y, landmarks[pips[i]].z])
            base = np.array([landmarks[mcp[i]].x, landmarks[mcp[i]].y, landmarks[mcp[i]].z])

            # Distance from MCP joint to tip vs pip
            tip_dist = np.linalg.norm(tip - base)
            pip_dist = np.linalg.norm(pip - base)

            if i == 0:
                # Thumb: check if tip is farther from MCP than pip AND extends outward
                if tip_dist > pip_dist * 1.15:
                    count += 1
            else:
                # Other fingers: tip significantly farther than pip + tip above pip in y
                tip_y = landmarks[tips[i]].y
                pip_y = landmarks[pips[i]].y
                if tip_dist > pip_dist * 1.1 and tip_y < pip_y + 0.03:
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
        return 1.0 / (palm_size + 0.001)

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
        frame = self.read_frame()
        if frame is None:
            return None, None

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)

        self.timestamp_ms += 16  # ~60fps
        result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)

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

        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            info["hand_detected"] = True
            landmarks = result.hand_landmarks[0]
            handedness = result.handedness[0][0].category_name

            info["finger_count"] = self.count_fingers(landmarks, handedness)
            info["hand_center"] = self.get_hand_center(landmarks)
            info["depth"] = self.get_hand_depth(landmarks)
            info["palm_dir"] = self.get_palm_orientation(landmarks)
            info["landmarks"] = landmarks

            if info["finger_count"] >= 2:
                info["fingertip_dir"] = self.get_fingertip_direction(landmarks)
                info["fingertip_mid"] = self.get_fingertip_midpoint(landmarks)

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

        else:
            if self.smoothed_center is None:
                return info, frame

        info["smoothed_center"] = self.smoothed_center
        info["smoothed_depth"] = self.smoothed_depth or 1.0

        return info, frame

    def release(self):
        self.cap.release()
        cv2.destroyAllWindows()
        self.landmarker.close()
