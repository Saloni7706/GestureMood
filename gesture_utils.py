import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import emoji
import os
from datetime import datetime

# Init MediaPipe
mp_face_mesh = mp.solutions.face_mesh
mp_hands = mp.solutions.hands
face_mesh = mp_face_mesh.FaceMesh()
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Init voice
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Create logs directory if missing
if not os.path.exists("logs"):
    os.makedirs("logs")

# Voice feedback
def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except:
        print("[!] Voice failed")

# Expression detection (enhanced)
def detect_expression(face_landmarks):
    if face_landmarks is None:
        return "No Face", "😶"

    top_lip = face_landmarks.landmark[13]
    bottom_lip = face_landmarks.landmark[14]
    distance = abs(top_lip.y - bottom_lip.y)

    left_eye = face_landmarks.landmark[159].y
    right_eye = face_landmarks.landmark[145].y
    eye_open = abs(left_eye - right_eye)

    # Rules for expressions
    if distance > 0.04 and eye_open > 0.015:
        return "Surprised", "😱"
    elif distance > 0.03:
        return "Happy", "😄"
    elif distance < 0.015 and eye_open < 0.01:
        return "Sad", "😢"
    elif eye_open < 0.005:
        return "Angry", "😠"
    elif distance > 0.025 and eye_open < 0.015:
        return "In Love", "😍"
    else:
        return "Neutral", "😐"

# Hand gesture detection (enhanced)
def detect_hand_gesture(hand_landmarks):
    if hand_landmarks is None:
        return "No Hand", "❓"

    fingers = []
    tip_ids = [4, 8, 12, 16, 20]

    for i in tip_ids:
        tip = hand_landmarks.landmark[i]
        lower = hand_landmarks.landmark[i - 2]

        if tip.y < lower.y:
            fingers.append(1)
        else:
            fingers.append(0)

    total_fingers = fingers.count(1)

    if total_fingers == 5:
        return "Open Palm", "🖐️"
    elif total_fingers == 0:
        return "Fist", "✊"
    elif fingers == [0, 1, 0, 0, 0]:
        return "Pointing", "👉"
    elif fingers == [1, 0, 0, 0, 0]:
        return "Thumbs Up", "👍"
    elif fingers == [0, 1, 1, 1, 1]:
        return "Thumbs Down", "👎"
    elif fingers == [0, 1, 0, 0, 1]:
        return "Victory", "✌️"
    elif fingers == [1, 1, 0, 0, 1]:
        return "Love You", "🤟"
    else:
        return "Hand Gesture", "🤙"

# Save logs with emoji
def log_emoji(expression, emoji_out):
    with open("logs/gesture_log.txt", "a", encoding="utf-8") as file:
        file.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {expression} {emoji_out}\n")

# Main detection function
def detect_gesture(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_results = face_mesh.process(img_rgb)
    hand_results = hands.process(img_rgb)

    face_exp, face_emoji = "None", ""
    hand_exp, hand_emoji = "None", ""

    # FACE
    if face_results.multi_face_landmarks:
        for landmarks in face_results.multi_face_landmarks:
            mp_drawing.draw_landmarks(
                frame, landmarks, mp_face_mesh.FACEMESH_CONTOURS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=1, circle_radius=1),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=1)
            )
            face_exp, face_emoji = detect_expression(landmarks)
            break

    # HAND
    if hand_results.multi_hand_landmarks:
        for hand in hand_results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, hand, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2),
                mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=2)
            )
            hand_exp, hand_emoji = detect_hand_gesture(hand)
            break

    combined_output = f"{face_emoji} {hand_emoji}"
    log_emoji(f"{face_exp} + {hand_exp}", combined_output)
    speak(f"{face_exp} and {hand_exp}")

    # Show on screen
    cv2.putText(frame, f"{face_exp} {face_emoji}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"{hand_exp} {hand_emoji}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

    return combined_output, frame
