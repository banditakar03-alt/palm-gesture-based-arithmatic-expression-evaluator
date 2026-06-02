import cv2
import mediapipe as mp
import numpy as np
import os

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

# ---------------- LABELS ----------------
labels = ['0','1','2','3','4','5','6','7','8','9',
          'plus','minus','multiply','divide','equalto',
          'backspace','clear']

# ---------------- CREATE FOLDERS ----------------
if not os.path.exists("landmark_data"):
    os.makedirs("landmark_data")

for label in labels:
    os.makedirs(f"landmark_data/{label}", exist_ok=True)

print("Press 0-9 for digits")
print("Press p=plus, m=minus, x=multiply, d=divide, e=equalto")
print("Press b=backspace, c=clear")
print("ESC to exit")

# ---------------- FUNCTION TO SAVE DATA ----------------
def save_data(label, landmarks):
    count = len(os.listdir(f"landmark_data/{label}"))
    np.save(f"landmark_data/{label}/{count}.npy", landmarks)
    print(f"Saved sample {count+1} for {label}")
    return count + 1

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    landmarks_list = []

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            for lm in hand_landmarks.landmark:
                landmarks_list.append(lm.x)
                landmarks_list.append(lm.y)

    key = cv2.waitKey(1) & 0xFF

    if landmarks_list:

        if key == ord('0'):
            save_data('0', landmarks_list)
        elif key == ord('1'):
            save_data('1', landmarks_list)
        elif key == ord('2'):
            save_data('2', landmarks_list)
        elif key == ord('3'):
            save_data('3', landmarks_list)
        elif key == ord('4'):
            save_data('4', landmarks_list)
        elif key == ord('5'):
            save_data('5', landmarks_list)
        elif key == ord('6'):
            save_data('6', landmarks_list)
        elif key == ord('7'):
            save_data('7', landmarks_list)
        elif key == ord('8'):
            save_data('8', landmarks_list)
        elif key == ord('9'):
            save_data('9', landmarks_list)
        elif key == ord('p'):
            save_data('plus', landmarks_list)
        elif key == ord('m'):
            save_data('minus', landmarks_list)
        elif key == ord('x'):
            save_data('multiply', landmarks_list)
        elif key == ord('d'):
            save_data('divide', landmarks_list)
        elif key == ord('e'):
            save_data('equalto', landmarks_list)
        elif key == ord('b'):
            save_data('backspace', landmarks_list)
        elif key == ord('c'):
            save_data('clear', landmarks_list)


    # ---------------- DISPLAY COUNT ON SCREEN ----------------
    y_offset = 30
    for label in labels:
        count = len(os.listdir(f"landmark_data/{label}"))
        cv2.putText(frame, f"{label}: {count}",
                    (10, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2)
        y_offset += 25

    cv2.putText(frame, "Show gesture and press key",
                (10, 450),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2)

    cv2.imshow("Collect Landmarks", frame)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
