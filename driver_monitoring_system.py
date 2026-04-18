import cv2
import time
import math
import threading
import platform
from collections import deque

import mediapipe as mp
import numpy as np


# =========================
# CONFIGURATION
# =========================
CAMERA_INDEX = 0
FRAME_WIDTH = 960
FRAME_HEIGHT = 540

# Eye Aspect Ratio thresholds
EAR_THRESHOLD = 0.23
CLOSED_EYES_CONSEC_FRAMES = 18

# Yawn detection thresholds
MAR_THRESHOLD = 0.65
YAWN_CONSEC_FRAMES = 12

# Head-down / distraction thresholds
HEAD_DOWN_ANGLE_THRESHOLD = 15  # degrees
HEAD_DOWN_CONSEC_FRAMES = 20

# Optional smoothing
EAR_SMOOTHING_WINDOW = 5
MAR_SMOOTHING_WINDOW = 5

SHOW_LANDMARKS = False


# =========================
# PLATFORM ALERT SOUND
# =========================
def play_alert_sound():
    system_name = platform.system().lower()
    try:
        if system_name == "windows":
            import winsound
            for _ in range(3):
                winsound.Beep(2200, 350)
                time.sleep(0.1)
        else:
            # Terminal bell fallback for non-Windows systems
            for _ in range(3):
                print("\a", end="", flush=True)
                time.sleep(0.35)
    except Exception:
        pass


class AlertManager:
    def __init__(self):
        self.alert_active = False
        self.lock = threading.Lock()

    def trigger(self):
        with self.lock:
            if self.alert_active:
                return
            self.alert_active = True
        threading.Thread(target=self._run_alert, daemon=True).start()

    def _run_alert(self):
        play_alert_sound()
        time.sleep(0.6)
        with self.lock:
            self.alert_active = False


# =========================
# UTILITY FUNCTIONS
# =========================
def euclidean_distance(p1, p2):
    return math.dist(p1, p2)


def eye_aspect_ratio(eye_points):
    """
    eye_points: 6 points in order [p1, p2, p3, p4, p5, p6]
    EAR = (||p2-p6|| + ||p3-p5||) / (2 * ||p1-p4||)
    """
    A = euclidean_distance(eye_points[1], eye_points[5])
    B = euclidean_distance(eye_points[2], eye_points[4])
    C = euclidean_distance(eye_points[0], eye_points[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)


def mouth_aspect_ratio(mouth_points):
    """
    Simple mouth open ratio using vertical / horizontal distance.
    mouth_points: [left_corner, upper_lip, lower_lip, right_corner]
    """
    horizontal = euclidean_distance(mouth_points[0], mouth_points[3])
    vertical = euclidean_distance(mouth_points[1], mouth_points[2])
    if horizontal == 0:
        return 0.0
    return vertical / horizontal


def draw_text(frame, text, org, color=(0, 255, 0), scale=0.7, thickness=2):
    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def get_point(landmarks, idx, width, height):
    lm = landmarks[idx]
    return int(lm.x * width), int(lm.y * height)


def get_head_tilt_angle(nose_tip, chin):
    dx = chin[0] - nose_tip[0]
    dy = chin[1] - nose_tip[1]
    angle = math.degrees(math.atan2(dy, dx))
    # Convert relative line angle to an easier “tilt-from-vertical-ish” number
    normalized = abs(90 - abs(angle))
    return normalized


# =========================
# MEDIAPIPE LANDMARK INDEXES
# =========================
# Face Mesh landmark references
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

MOUTH_IDX = {
    "left": 61,
    "right": 291,
    "upper": 13,
    "lower": 14,
}

HEAD_POSE_IDX = {
    "nose": 1,
    "chin": 152,
}


# =========================
# MAIN DRIVER MONITOR CLASS
# =========================
class DriverMonitoringSystem:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.alert_manager = AlertManager()

        self.closed_eyes_counter = 0
        self.yawn_counter = 0
        self.head_down_counter = 0

        self.total_drowsy_alerts = 0
        self.total_yawns = 0

        self.ear_history = deque(maxlen=EAR_SMOOTHING_WINDOW)
        self.mar_history = deque(maxlen=MAR_SMOOTHING_WINDOW)

        self.blink_count = 0
        self.eyes_currently_closed = False
        self.start_time = time.time()

    def process_frame(self, frame):
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb_frame)

        status_text = "ALERT"
        status_color = (0, 255, 0)

        if result.multi_face_landmarks:
            face_landmarks = result.multi_face_landmarks[0].landmark

            left_eye = [get_point(face_landmarks, idx, w, h) for idx in LEFT_EYE_IDX]
            right_eye = [get_point(face_landmarks, idx, w, h) for idx in RIGHT_EYE_IDX]

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0
            self.ear_history.append(ear)
            smooth_ear = float(np.mean(self.ear_history))

            mouth_points = [
                get_point(face_landmarks, MOUTH_IDX["left"], w, h),
                get_point(face_landmarks, MOUTH_IDX["upper"], w, h),
                get_point(face_landmarks, MOUTH_IDX["lower"], w, h),
                get_point(face_landmarks, MOUTH_IDX["right"], w, h),
            ]
            mar = mouth_aspect_ratio(mouth_points)
            self.mar_history.append(mar)
            smooth_mar = float(np.mean(self.mar_history))

            nose_tip = get_point(face_landmarks, HEAD_POSE_IDX["nose"], w, h)
            chin = get_point(face_landmarks, HEAD_POSE_IDX["chin"], w, h)
            head_down_angle = get_head_tilt_angle(nose_tip, chin)

            if SHOW_LANDMARKS:
                for point in left_eye + right_eye + mouth_points + [nose_tip, chin]:
                    cv2.circle(frame, point, 2, (255, 255, 0), -1)

            # Draw eye and mouth contours
            cv2.polylines(frame, [np.array(left_eye)], True, (255, 255, 0), 1)
            cv2.polylines(frame, [np.array(right_eye)], True, (255, 255, 0), 1)
            cv2.line(frame, mouth_points[0], mouth_points[3], (255, 0, 255), 2)
            cv2.line(frame, mouth_points[1], mouth_points[2], (255, 0, 255), 2)
            cv2.line(frame, nose_tip, chin, (0, 255, 255), 2)

            # Blink detection
            if smooth_ear < EAR_THRESHOLD:
                self.closed_eyes_counter += 1
                if not self.eyes_currently_closed:
                    self.eyes_currently_closed = True
            else:
                if self.eyes_currently_closed:
                    self.blink_count += 1
                self.eyes_currently_closed = False
                self.closed_eyes_counter = 0

            # Yawn detection
            if smooth_mar > MAR_THRESHOLD:
                self.yawn_counter += 1
            else:
                if self.yawn_counter >= YAWN_CONSEC_FRAMES:
                    self.total_yawns += 1
                self.yawn_counter = 0

            # Head-down / distraction detection
            if head_down_angle > HEAD_DOWN_ANGLE_THRESHOLD:
                self.head_down_counter += 1
            else:
                self.head_down_counter = 0

            # Alert logic
            drowsy = self.closed_eyes_counter >= CLOSED_EYES_CONSEC_FRAMES
            yawning = self.yawn_counter >= YAWN_CONSEC_FRAMES
            head_down = self.head_down_counter >= HEAD_DOWN_CONSEC_FRAMES

            if drowsy or yawning or head_down:
                status_text = "DROWSY / DISTRACTED"
                status_color = (0, 0, 255)
                self.alert_manager.trigger()

                if drowsy:
                    self.total_drowsy_alerts += 1
                    draw_text(frame, "WARNING: Eyes closed too long!", (20, 110), (0, 0, 255), 0.8, 2)
                if yawning:
                    draw_text(frame, "WARNING: Yawning detected!", (20, 145), (0, 140, 255), 0.8, 2)
                if head_down:
                    draw_text(frame, "WARNING: Head down / distracted!", (20, 180), (0, 0, 200), 0.8, 2)

            # Metrics
            draw_text(frame, f"EAR: {smooth_ear:.3f}", (20, 35), (255, 255, 255), 0.65, 2)
            draw_text(frame, f"MAR: {smooth_mar:.3f}", (20, 65), (255, 255, 255), 0.65, 2)
            draw_text(frame, f"Head Tilt: {head_down_angle:.1f}", (20, 95), (255, 255, 255), 0.65, 2)

        else:
            status_text = "NO FACE DETECTED"
            status_color = (0, 165, 255)

        # Top banner
        cv2.rectangle(frame, (0, 0), (w, 60), (20, 20, 20), -1)
        draw_text(frame, f"Status: {status_text}", (20, 40), status_color, 0.9, 2)

        # Footer stats
        elapsed = int(time.time() - self.start_time)
        minutes = elapsed // 60
        seconds = elapsed % 60
        stats_y = h - 20
        draw_text(frame, f"Blinks: {self.blink_count}", (20, stats_y), (255, 255, 255), 0.65, 2)
        draw_text(frame, f"Yawns: {self.total_yawns}", (180, stats_y), (255, 255, 255), 0.65, 2)
        draw_text(frame, f"Runtime: {minutes:02d}:{seconds:02d}", (320, stats_y), (255, 255, 255), 0.65, 2)

        return frame

    def run(self):
        cap = cv2.VideoCapture(CAMERA_INDEX)

        if not cap.isOpened():
            print("Error: Could not open webcam.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

        print("Driver Monitoring System started...")
        print("Press 'q' to quit.")

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read frame from webcam.")
                    break

                frame = cv2.flip(frame, 1)
                processed_frame = self.process_frame(frame)

                cv2.imshow("Driver Monitoring System", processed_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.face_mesh.close()
            print("System closed.")


if __name__ == "__main__":
    app = DriverMonitoringSystem()
    app.run()
