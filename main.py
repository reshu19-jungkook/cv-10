import cv2
import mediapipe as mp
import numpy as np

# ------------------ Helper function ------------------
def calculate_angle(a, b, c):
    """Calculate angle between three points"""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians*180.0/np.pi)

    if angle > 180.0:
        angle = 360 - angle
    return angle

# ------------------ Mediapipe setup ------------------
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# ------------------ Video capture ------------------
cap = cv2.VideoCapture(0)

# ------------------ Counters ------------------
squat_counter = 0
pushup_counter = 0
squat_stage = None
pushup_stage = None

# ------------------ Pose detection ------------------
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Recolor image
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results = pose.process(image)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            landmarks = results.pose_landmarks.landmark

            # ------------------ Squat joints ------------------
            left_hip = [landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].x,
                        landmarks[mp_pose.PoseLandmark.LEFT_HIP.value].y]
            left_knee = [landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].x,
                         landmarks[mp_pose.PoseLandmark.LEFT_KNEE.value].y]
            left_ankle = [landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].x,
                          landmarks[mp_pose.PoseLandmark.LEFT_ANKLE.value].y]

            right_hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                         landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]
            right_knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                          landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y]
            right_ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]

            # ------------------ Push-up joints ------------------
            left_shoulder = [landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].x,
                             landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value].y]
            left_elbow = [landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].x,
                          landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value].y]
            left_wrist = [landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].x,
                          landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value].y]

            right_shoulder = [landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].x,
                              landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value].y]
            right_elbow = [landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value].y]
            right_wrist = [landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].x,
                           landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value].y]

            # ------------------ Calculate angles ------------------
            # Squat
            left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)
            right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)
            knee_angle = (left_knee_angle + right_knee_angle) / 2

            # Push-up
            left_elbow_angle = calculate_angle(left_shoulder, left_elbow, left_wrist)
            right_elbow_angle = calculate_angle(right_shoulder, right_elbow, right_wrist)
            elbow_angle = (left_elbow_angle + right_elbow_angle) / 2

            left_hip_angle = calculate_angle(left_shoulder, left_hip, left_knee)
            right_hip_angle = calculate_angle(right_shoulder, right_hip, right_knee)
            hip_angle = (left_hip_angle + right_hip_angle) / 2

            # ------------------ Squat stage logic ------------------
            squat_up = 160
            squat_down = 100

            if knee_angle > squat_up:
                squat_stage = "up"
            elif knee_angle < squat_down and squat_stage == "up":
                squat_stage = "down"
                squat_counter += 1

            # Squat feedback
            if knee_angle < squat_down and hip_angle < 140:
                squat_feedback = "Good Squat Form"
                squat_color = (0, 255, 0)
            else:
                squat_feedback = "Wrong Squat Form"
                squat_color = (0, 0, 255)

            # ------------------ Push-up stage logic ------------------
            pushup_up = 160
            pushup_down = 90

            if elbow_angle > pushup_up:
                pushup_stage = "up"
            elif elbow_angle < pushup_down and pushup_stage == "up":
                pushup_stage = "down"
                pushup_counter += 1

            # Push-up feedback
            if elbow_angle < pushup_down and hip_angle > 150:
                pushup_feedback = "Good Push-up Form"
                pushup_color = (0, 255, 0)
            else:
                pushup_feedback = "Wrong Push-up Form"
                pushup_color = (0, 0, 255)

        except:
            squat_feedback = "Detecting..."
            pushup_feedback = "Detecting..."
            squat_color = (255, 255, 0)
            pushup_color = (255, 255, 0)

        # ------------------ Display counters and feedback ------------------
        cv2.putText(image, f"Squats: {squat_counter}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, squat_color, 2, cv2.LINE_AA)
        cv2.putText(image, f"Push-ups: {pushup_counter}", (10, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, pushup_color, 2, cv2.LINE_AA)
        cv2.putText(image, squat_feedback, (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, squat_color, 2, cv2.LINE_AA)
        cv2.putText(image, pushup_feedback, (10, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, pushup_color, 2, cv2.LINE_AA)

        # Draw pose landmarks
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        # Show image
        cv2.imshow("Workout Detector", image)

        if cv2.waitKey(10) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
