from gesture_utils import detect_gesture
import cv2

cap = cv2.VideoCapture(0)
print("[INFO] Webcam started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    emoji, out_frame = detect_gesture(frame)
    cv2.imshow("Facial + Hand Gesture Emoji 😍", out_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
