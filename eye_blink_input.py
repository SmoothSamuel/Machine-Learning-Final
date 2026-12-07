"""Shared webcam eye tracking for the standalone detector and Space Invaders."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from eye_state_model import EyeStateClassifier


EYE_A = (33, 160, 158, 133, 153, 144)
EYE_B = (362, 385, 387, 263, 373, 380)
EAR_WINK_MAX = 0.16
EAR_WINK_GAP = 0.035
EAR_CLOSED_THRESHOLD = 0.20


def merge_ear_closure(
    model_closed: Optional[bool],
    eye_ear: float,
) -> Optional[bool]:
    if eye_ear <= EAR_CLOSED_THRESHOLD:
        return True
    return model_closed


def apply_ear_wink_fallback(
    left_closed: Optional[bool],
    right_closed: Optional[bool],
    left_ear: float,
    right_ear: float,
) -> tuple[Optional[bool], Optional[bool]]:
    if left_ear <= EAR_WINK_MAX and right_ear - left_ear >= EAR_WINK_GAP:
        return True, False
    if right_ear <= EAR_WINK_MAX and left_ear - right_ear >= EAR_WINK_GAP:
        return False, True
    return left_closed, right_closed


class BlinkFireGate:
    def __init__(self, confirmation_frames: int = 2):
        if confirmation_frames < 1:
            raise ValueError("confirmation_frames must be at least 1.")
        self.confirmation_frames = confirmation_frames
        self.closed_frames = 0
        self.fired = False

    def update(self, left_closed: Optional[bool], right_closed: Optional[bool]) -> bool:
        if left_closed is not True or right_closed is not True:
            self.closed_frames = 0
            self.fired = False
            return False

        self.closed_frames += 1
        if self.closed_frames >= self.confirmation_frames and not self.fired:
            self.fired = True
            return True
        return False


@dataclass
class EyeFrame:
    image: np.ndarray
    left_closed: Optional[bool]
    right_closed: Optional[bool]
    left_points: Optional[np.ndarray]
    right_points: Optional[np.ndarray]
    left_ear: Optional[float]
    right_ear: Optional[float]
    model_enabled: bool


def eye_aspect_ratio(points: np.ndarray) -> float:
    """Return the eye aspect ratio (vertical eye opening / eye width)."""
    vertical_a = np.linalg.norm(points[1] - points[5])
    vertical_b = np.linalg.norm(points[2] - points[4])
    horizontal = np.linalg.norm(points[0] - points[3])
    if horizontal < 1e-6:
        return 0.0
    return float((vertical_a + vertical_b) / (2.0 * horizontal))


def eye_points(face_landmarks, indices, width: int, height: int) -> np.ndarray:
    return np.array(
        [[face_landmarks[i].x * width, face_landmarks[i].y * height] for i in indices],
        dtype=np.float32,
    )


class EyeBlinkInput:
    def __init__(self, camera_index: int = 0, threshold: float = 0.21, smooth_frames: int = 3):
        if threshold <= 0 or smooth_frames < 1:
            raise ValueError("Threshold must be positive and smooth-frames must be at least 1.")

        self.threshold = threshold
        self.history = {
            "left": deque(maxlen=smooth_frames),
            "right": deque(maxlen=smooth_frames),
        }
        model_path = Path(__file__).with_name("eye_state_model.pth")
        self.classifier = EyeStateClassifier(model_path) if model_path.is_file() else None
        if self.classifier is None:
            print("No trained PyTorch eye model found; using the EAR threshold baseline.")
            print("Train it with train_eye_model.py to enable learned eye classification.")
        else:
            print(f"Loaded PyTorch eye model from {model_path}.")

        self.camera = cv2.VideoCapture(camera_index)
        if not self.camera.isOpened():
            self.camera.release()
            raise RuntimeError(
                f"Could not open webcam {camera_index}. Check the camera connection and OS camera permission."
            )

        try:
            self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        except Exception:
            self.camera.release()
            raise

    def read(self) -> EyeFrame:
        ok, frame = self.camera.read()
        if not ok or frame is None:
            raise RuntimeError("Could not read a frame from the webcam.")

        frame = cv2.flip(frame, 1)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self.face_mesh.process(rgb)

        if not result.multi_face_landmarks:
            self.history["left"].clear()
            self.history["right"].clear()
            return EyeFrame(frame, None, None, None, None, None, None, self.classifier is not None)

        landmarks = result.multi_face_landmarks[0].landmark
        eye_a = eye_points(landmarks, EYE_A, width, height)
        eye_b = eye_points(landmarks, EYE_B, width, height)
        if eye_a[:, 0].mean() < eye_b[:, 0].mean():
            left_points, right_points = eye_a, eye_b
        else:
            left_points, right_points = eye_b, eye_a

        left_ear = eye_aspect_ratio(left_points)
        right_ear = eye_aspect_ratio(right_points)
        self.history["left"].append(left_ear)
        self.history["right"].append(right_ear)
        left_ear = float(np.mean(self.history["left"]))
        right_ear = float(np.mean(self.history["right"]))
        if self.classifier is None:
            left_closed = left_ear <= self.threshold
            right_closed = right_ear <= self.threshold
        else:
            left_crop = self._crop_eye(frame, left_points)
            right_crop = self._crop_eye(frame, right_points)
            left_closed = self.classifier.predict_closed(left_crop)
            right_closed = self.classifier.predict_closed(right_crop)
            left_closed = merge_ear_closure(left_closed, left_ear)
            right_closed = merge_ear_closure(right_closed, right_ear)
            left_closed, right_closed = apply_ear_wink_fallback(
                left_closed,
                right_closed,
                left_ear,
                right_ear,
            )

        return EyeFrame(
            frame,
            left_closed,
            right_closed,
            left_points,
            right_points,
            left_ear,
            right_ear,
            self.classifier is not None,
        )

    @staticmethod
    def _crop_eye(frame: np.ndarray, points: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        eye_width = max(float(np.ptp(points[:, 0])), 1.0)
        eye_height = max(float(np.ptp(points[:, 1])), 1.0)
        pad_x = int(eye_width * 0.3)
        pad_y = int(eye_height * 1.0)
        x1 = max(0, int(points[:, 0].min()) - pad_x)
        x2 = min(width, int(points[:, 0].max()) + pad_x + 1)
        y1 = max(0, int(points[:, 1].min()) - pad_y)
        y2 = min(height, int(points[:, 1].max()) + pad_y + 1)
        return frame[y1:y2, x1:x2]

    def close(self) -> None:
        self.camera.release()
        self.face_mesh.close()
