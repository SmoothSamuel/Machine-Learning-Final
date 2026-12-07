#!/usr/bin/env python3
"""Standalone webcam eye-blink detector using OpenCV and MediaPipe Face Mesh.

Press q or Escape in the preview window to quit.
"""

from __future__ import annotations

import argparse
import sys

import cv2
from eye_blink_input import EyeBlinkInput


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect left/right eye closure from a mirrored webcam preview."
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--threshold", type=float, default=0.21,
        help="Eye aspect ratio at or below which an eye counts as closed (default: 0.21).",
    )
    parser.add_argument(
        "--smooth-frames", type=int, default=3,
        help="Number of recent frames averaged to reduce flicker (default: 3).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        detector = EyeBlinkInput(args.camera, args.threshold, args.smooth_frames)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1

    window_name = "Eye Blink Detector (q / Esc to quit)"
    print("Webcam started. Press q or Escape in the preview window to quit.")
    try:
        while True:
            try:
                eye_frame = detector.read()
            except RuntimeError as error:
                print(f"{error} Stopping.", file=sys.stderr)
                return 1

            frame = eye_frame.image

            if eye_frame.left_closed is None or eye_frame.right_closed is None:
                status = "NO FACE / UNCERTAIN"
                cv2.putText(frame, status, (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
                            0.85, (0, 0, 255), 2, cv2.LINE_AA)
            else:
                left_points = eye_frame.left_points
                right_points = eye_frame.right_points
                left_closed = eye_frame.left_closed is True
                right_closed = eye_frame.right_closed is True

                if left_closed and right_closed:
                    status = "BOTH EYES CLOSED"
                elif left_closed:
                    status = "LEFT EYE CLOSED"
                elif right_closed:
                    status = "RIGHT EYE CLOSED"
                else:
                    status = "BOTH EYES OPEN"

                for points, color in ((left_points, (255, 180, 0)), (right_points, (0, 220, 0))):
                    for x, y in points.astype(int):
                        cv2.circle(frame, (x, y), 2, color, -1, cv2.LINE_AA)
                cv2.putText(frame, status, (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
                            0.9, (0, 220, 0) if "OPEN" in status else (0, 165, 255),
                            2, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    f"Left EAR: {eye_frame.left_ear:.2f}   Right EAR: {eye_frame.right_ear:.2f}",
                    (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA,
                )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        print("Stopped by keyboard interrupt.")
    finally:
        detector.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
