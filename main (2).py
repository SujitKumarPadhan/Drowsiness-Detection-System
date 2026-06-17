import cv2
import mediapipe as mp
import numpy as np
import winsound
import time
import math
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_PATH = r"C:\Users\padha\OneDrive\Desktop\prac\model\face_landmarker.task"

# Eye thresholds
EAR_THRESHOLD = 0.20
BLINK_THRESHOLD = 0.60

# Yawning thresholds
MAR_THRESHOLD = 0.60
JAW_OPEN_THRESHOLD = 0.40
YAWN_DURATION_THRESH = 1.0  # seconds to confirm a yawn

# Time thresholds
DROWSY_TIME = 1.5
MICROSLEEP_TIME = 3.0
AWAY_TIME_THRESH = 2.0

FONT = cv2.FONT_HERSHEY_SIMPLEX

# ==========================================
# ALARM & AUDIO
# ==========================================
alarm_playing = False

def play_alarm(freq=2500, dur=1000):
    global alarm_playing
    if not alarm_playing:
        winsound.Beep(freq, dur)
        alarm_playing = True

def stop_alarm():
    global alarm_playing
    alarm_playing = False

# ==========================================
# MEDIAPIPE INITIALIZATION
# ==========================================
try:
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)
except Exception as e:
    print(f"Error loading MediaPipe model: {e}")
    print("Please ensure the MODEL_PATH is correct and the .task file exists.")
    exit()

# ==========================================
# LANDMARK INDICES
# ==========================================
# Eyes
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# Iris
LEFT_IRIS = [468, 469, 470, 471]
RIGHT_IRIS = [473, 474, 475, 476]

# Mouth
UPPER_LIP = 13
LOWER_LIP = 14
LEFT_MOUTH = 78
RIGHT_MOUTH = 308
MOUTH_OUTLINE = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]

# Face
NOSE = 1
CHIN = 152

# ==========================================
# HELPER FUNCTIONS
# ==========================================
def distance(p1, p2):
    return np.linalg.norm(np.array(p1) - np.array(p2))

def compute_ear(eye):
    A = distance(eye[1], eye[5])
    B = distance(eye[2], eye[4])
    C = distance(eye[0], eye[3])
    return (A + B) / (2 * C) if C != 0 else 0

def compute_mar(landmarks):
    upper = np.array([landmarks[UPPER_LIP].x, landmarks[UPPER_LIP].y])
    lower = np.array([landmarks[LOWER_LIP].x, landmarks[LOWER_LIP].y])
    left = np.array([landmarks[LEFT_MOUTH].x, landmarks[LEFT_MOUTH].y])
    right = np.array([landmarks[RIGHT_MOUTH].x, landmarks[RIGHT_MOUTH].y])
    
    vertical = np.linalg.norm(upper - lower)
    horizontal = np.linalg.norm(left - right)
    return vertical / horizontal if horizontal != 0 else 0

def iris_center(landmarks, indices, w, h):
    pts = np.array([[landmarks[idx].x * w, landmarks[idx].y * h] for idx in indices])
    return np.mean(pts, axis=0)

def rotation_matrix_to_euler_angles(R):
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6

    if not singular:
        x = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(-R[2, 0], sy)
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        y = math.atan2(-R[2, 0], sy)
        z = 0
    return np.degrees(x), np.degrees(y), np.degrees(z)

def draw_progress_bar(img, x, y, w, h, progress, bg_color=(50, 50, 50), fill_color=(0, 255, 0), text=""):
    cv2.rectangle(img, (x, y), (x + w, y + h), bg_color, -1)
    fill_w = int(w * max(0.0, min(1.0, progress)))
    cv2.rectangle(img, (x, y), (x + fill_w, y + h), fill_color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 1)
    if text:
        cv2.putText(img, text, (x + 5, y + h - 5), FONT, 0.4, (255, 255, 255), 1)

def draw_transparent_panel(img, x, y, w, h, color, alpha=0.5):
    overlay = img.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

def get_blendshape_score(blendshapes, name):
    for item in blendshapes:
        if item.category_name == name:
            return item.score
    return 0.0

# ==========================================
# STATE VARIABLES
# ==========================================
closed_start = None
closed_frames = 0
total_frames = 0
driver_state = "NORMAL"

yawn_start = None
is_yawning = False
yawn_count = 0

away_start = None
attention_score = 100.0
fatigue_score = 0.0

prev_time = time.time()

# ==========================================
# CAMERA INITIALIZATION
# ==========================================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Cannot open camera")
    exit()

# ==========================================
# MAIN LOOP
# ==========================================
while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    
    results = detector.detect(mp_image)
    
    # FPS Calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
    prev_time = curr_time
    total_frames += 1

    # Overlay layer for drawing
    overlay = frame.copy()

    # Default values
    avg_ear = 0
    mar = 0
    jaw_open = 0
    pitch, yaw, roll = 0, 0, 0
    gaze_distraction = "FORWARD"
    head_pose_state = "HEAD FORWARD"
    eye_closed_duration = 0
    yawn_progress = 0
    phone_distraction = False

    if results.face_landmarks:
        landmarks = results.face_landmarks[0]
        
        # ------------------------------------------
        # EYE & BLENDSHAPES
        # ------------------------------------------
        left_eye_pts = [(landmarks[idx].x, landmarks[idx].y) for idx in LEFT_EYE]
        right_eye_pts = [(landmarks[idx].x, landmarks[idx].y) for idx in RIGHT_EYE]
        
        avg_ear = (compute_ear(left_eye_pts) + compute_ear(right_eye_pts)) / 2.0
        
        left_blink, right_blink, jaw_open = 0, 0, 0
        if results.face_blendshapes:
            blendshapes = results.face_blendshapes[0]
            left_blink = get_blendshape_score(blendshapes, "eyeBlinkLeft")
            right_blink = get_blendshape_score(blendshapes, "eyeBlinkRight")
            jaw_open = get_blendshape_score(blendshapes, "jawOpen")

        # ------------------------------------------
        # DROWSINESS (EAR & BLINKS)
        # ------------------------------------------
        eye_closed = (avg_ear < EAR_THRESHOLD) or (left_blink > BLINK_THRESHOLD and right_blink > BLINK_THRESHOLD)
        
        if eye_closed:
            closed_frames += 1
            if closed_start is None:
                closed_start = time.time()
            eye_closed_duration = time.time() - closed_start
        else:
            eye_closed_duration = 0
            closed_start = None
            stop_alarm()

        if eye_closed_duration > MICROSLEEP_TIME:
            driver_state = "MICROSLEEP"
            play_alarm(2500, 1000)
            fatigue_score = min(100.0, fatigue_score + 1.0)
        elif eye_closed_duration > DROWSY_TIME:
            driver_state = "DROWSY"
            play_alarm(2000, 500)
            fatigue_score = min(100.0, fatigue_score + 0.5)
        else:
            driver_state = "NORMAL"
            fatigue_score = max(0.0, fatigue_score - 0.1)

        # ------------------------------------------
        # YAWNING (MAR + JAW OPEN)
        # ------------------------------------------
        mar = compute_mar(landmarks)
        yawn_progress = min(1.0, (jaw_open / JAW_OPEN_THRESHOLD))
        
        if mar > MAR_THRESHOLD or jaw_open > JAW_OPEN_THRESHOLD:
            if yawn_start is None:
                yawn_start = time.time()
            elif time.time() - yawn_start > YAWN_DURATION_THRESH and not is_yawning:
                is_yawning = True
                yawn_count += 1
                fatigue_score = min(100.0, fatigue_score + 5.0)
        else:
            yawn_start = None
            is_yawning = False

        # ------------------------------------------
        # HEAD POSE (TRANSFORMATION MATRIX)
        # ------------------------------------------
        if results.facial_transformation_matrixes:
            mat = results.facial_transformation_matrixes[0]
            # Extract 3x3 rotation
            R = np.array([
                [mat[0,0], mat[0,1], mat[0,2]],
                [mat[1,0], mat[1,1], mat[1,2]],
                [mat[2,0], mat[2,1], mat[2,2]]
            ])
            pitch, yaw, roll = rotation_matrix_to_euler_angles(R)
            
            # MediaPipe coordinate system adaptation
            if pitch < -15: head_pose_state = "HEAD UP"
            elif pitch > 15: head_pose_state = "HEAD DOWN"
            elif yaw < -20: head_pose_state = "HEAD RIGHT"
            elif yaw > 20: head_pose_state = "HEAD LEFT"
            elif abs(roll) > 20: head_pose_state = "HEAD TILTED"
            else: head_pose_state = "HEAD FORWARD"

        # ------------------------------------------
        # GAZE TRACKING
        # ------------------------------------------
        left_center = iris_center(landmarks, LEFT_IRIS, w, h)
        right_center = iris_center(landmarks, RIGHT_IRIS, w, h)
        gaze_x = (landmarks[LEFT_IRIS[0]].x + landmarks[RIGHT_IRIS[0]].x) / 2.0
        
        if gaze_x < 0.43: gaze_distraction = "LOOKING RIGHT"
        elif gaze_x > 0.57: gaze_distraction = "LOOKING LEFT"
        else: gaze_distraction = "FORWARD"

        # ------------------------------------------
        # ATTENTION & PHONE DISTRACTION
        # ------------------------------------------
        is_distracted = (head_pose_state != "HEAD FORWARD" and head_pose_state != "HEAD UP") or (gaze_distraction != "FORWARD")
        
        if head_pose_state == "HEAD DOWN" and gaze_distraction == "FORWARD":
            phone_distraction = True
        else:
            phone_distraction = False

        if is_distracted:
            if away_start is None: away_start = time.time()
            away_duration = time.time() - away_start
            attention_score = max(0.0, attention_score - 0.5)
            if away_duration > AWAY_TIME_THRESH:
                play_alarm(1500, 300)
        else:
            away_start = None
            attention_score = min(100.0, attention_score + 0.5)

        # ------------------------------------------
        # VISUALIZATIONS
        # ------------------------------------------
        # Draw face bounding box
        x_min = int(min([l.x for l in landmarks]) * w)
        y_min = int(min([l.y for l in landmarks]) * h)
        x_max = int(max([l.x for l in landmarks]) * w)
        y_max = int(max([l.y for l in landmarks]) * h)
        cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 255, 255), 1)

        # Draw Eyes
        for idx in LEFT_EYE + RIGHT_EYE:
            cv2.circle(frame, (int(landmarks[idx].x * w), int(landmarks[idx].y * h)), 1, (0, 255, 255), -1)
        
        # Draw Iris
        cv2.circle(frame, (int(left_center[0]), int(left_center[1])), 3, (0, 0, 255), -1)
        cv2.circle(frame, (int(right_center[0]), int(right_center[1])), 3, (0, 0, 255), -1)

        # Draw Mouth Bounding Box & Landmarks
        m_x_min = int(min([landmarks[idx].x for idx in MOUTH_OUTLINE]) * w)
        m_y_min = int(min([landmarks[idx].y for idx in MOUTH_OUTLINE]) * h)
        m_x_max = int(max([landmarks[idx].x for idx in MOUTH_OUTLINE]) * w)
        m_y_max = int(max([landmarks[idx].y for idx in MOUTH_OUTLINE]) * h)
        cv2.rectangle(frame, (m_x_min, m_y_min), (m_x_max, m_y_max), (0, 255, 0) if not is_yawning else (0, 0, 255), 1)

    # ------------------------------------------
    # DASHBOARD UI
    # ------------------------------------------
    perclos = (closed_frames / max(total_frames, 1)) * 100

    # Main Status Panel (Top Left)
    draw_transparent_panel(frame, 10, 10, 320, 220, (0, 0, 0), 0.6)
    cv2.putText(frame, "ADAS DRIVER MONITOR", (20, 35), FONT, 0.7, (255, 255, 255), 2)
    cv2.line(frame, (15, 45), (320, 45), (255, 255, 255), 1)
    
    # State coloring
    state_color = (0, 255, 0)
    if driver_state == "DROWSY": state_color = (0, 165, 255)
    elif driver_state == "MICROSLEEP": state_color = (0, 0, 255)

    cv2.putText(frame, f"STATE: {driver_state}", (20, 75), FONT, 0.8, state_color, 2)
    cv2.putText(frame, f"HEAD : {head_pose_state}", (20, 105), FONT, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, f"GAZE : {gaze_distraction}", (20, 135), FONT, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, f"PERCLOS : {perclos:.1f}%", (20, 165), FONT, 0.6, (255, 255, 0), 1)
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 215), FONT, 0.5, (0, 255, 0), 1)

    # Metrics Panel (Top Right)
    draw_transparent_panel(frame, w - 280, 10, 270, 180, (0, 0, 0), 0.6)
    cv2.putText(frame, "METRICS", (w - 270, 35), FONT, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"EAR: {avg_ear:.3f}", (w - 270, 65), FONT, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"MAR: {mar:.3f}", (w - 270, 90), FONT, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"Yaw/Pitch: {yaw:.0f}/{pitch:.0f}", (w - 270, 115), FONT, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, f"Yawn Count: {yawn_count}", (w - 270, 140), FONT, 0.5, (255, 100, 100), 1)

    # Progress Bars (Bottom Left)
    draw_transparent_panel(frame, 10, h - 140, 320, 130, (0, 0, 0), 0.6)
    draw_progress_bar(frame, 20, h - 120, 200, 15, fatigue_score / 100.0, fill_color=(0, 0, 255), text="Fatigue")
    draw_progress_bar(frame, 20, h - 90, 200, 15, attention_score / 100.0, fill_color=(0, 255, 0), text="Attention")
    draw_progress_bar(frame, 20, h - 60, 200, 15, yawn_progress, fill_color=(255, 165, 0), text="Yawn Lvl")

    # Alerts Panel (Bottom Right / Center)
    alert_y = h - 50
    if is_yawning:
        cv2.putText(frame, "YAWNING DETECTED", (w//2 - 100, alert_y), FONT, 0.8, (0, 165, 255), 2)
        alert_y -= 40
    if phone_distraction:
        cv2.putText(frame, "PHONE DISTRACTION WARNING", (w//2 - 160, alert_y), FONT, 0.8, (0, 0, 255), 2)
        alert_y -= 40
    if away_start is not None and (time.time() - away_start) > 1.0:
        cv2.putText(frame, "EYES ON ROAD!", (w//2 - 100, alert_y), FONT, 0.8, (0, 0, 255), 2)

    # ------------------------------------------
    # RENDER
    # ------------------------------------------
    cv2.imshow("Advanced Driver Monitoring System", frame)

    key = cv2.waitKey(1)
    if key == 27:  # ESC
        break

# ==========================================
# CLEANUP
# ==========================================
cap.release()
cv2.destroyAllWindows()
stop_alarm()

