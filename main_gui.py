import tkinter as tk
from PIL import Image, ImageTk
import threading
import cv2
import mediapipe as mp
import numpy as np
import pyttsx3
import emoji
import time

# Initialize face mesh
mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Emojis mapping
EMOJI_MAP = {
    "neutral": emoji.emojize(":neutral_face:"),
    "happy": emoji.emojize(":smile:"),
    "surprised": emoji.emojize(":astonished:")
}

# Text-to-speech engine
engine = pyttsx3.init()
engine.setProperty('rate', 150)

# Detect emoji from face
def detect_emoji(frame):
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(img_rgb)
    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark
        left_mouth = landmarks[61]
        right_mouth = landmarks[291]
        top_lip = landmarks[13]
        bottom_lip = landmarks[14]

        mouth_width = np.linalg.norm(
            np.array([left_mouth.x, left_mouth.y]) - np.array([right_mouth.x, right_mouth.y])
        )
        mouth_open = np.linalg.norm(
            np.array([top_lip.y]) - np.array([bottom_lip.y])
        )

        if mouth_open > 0.05 and mouth_width > 0.1:
            return "happy"
        elif mouth_open > 0.1:
            return "surprised"
        else:
            return "neutral"
    return "neutral"

# Update emoji in GUI
def update_emoji():
    cap = cv2.VideoCapture(0)
    prev_emoji = ""
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        emoji_key = detect_emoji(frame)
        emoji_val = EMOJI_MAP.get(emoji_key, EMOJI_MAP["neutral"])

        if emoji_key != prev_emoji:
            emoji_var.set(emoji_val)
            prev_emoji = emoji_key
            engine.say(f"Feeling {emoji_key}")
            engine.runAndWait()

        time.sleep(0.5)

# Tkinter GUI
root = tk.Tk()
root.title("Real-Time Emoji Mood Tracker 🧠❤️")
root.geometry("320x240")
emoji_var = tk.StringVar()
emoji_var.set("😐")

label = tk.Label(root, textvariable=emoji_var, font=("Arial", 100))
label.pack(expand=True)

threading.Thread(target=update_emoji, daemon=True).start()
root.mainloop()
