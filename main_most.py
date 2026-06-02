import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import time

# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model("landmark_model.h5")
class_names = np.load("label_classes.npy", allow_pickle=True)

symbol_map = {
    'plus': '+',
    'minus': '-',
    'multiply': '*',
    'divide': '/',
    'equalto': '='
}

# ---------------- MEDIAPIPE SETUP ----------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)

expression = ""
result = ""
last_time = 0
delay = 0.8  # Gesture cooldown time

recent_predictions = []
last_added_label = None

# ---------------- MAIN LOOP ----------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    label = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

            # -------- EXTRACT LANDMARKS --------
            landmarks_list = []
            for lm in hand_landmarks.landmark:
                landmarks_list.append(lm.x)
                landmarks_list.append(lm.y)

            landmarks_list = np.array(landmarks_list)

            # -------- NORMALIZATION (MATCH TRAINING) --------
            wrist_x = landmarks_list[0]
            wrist_y = landmarks_list[1]

            normalized = []

            for i in range(0, 42, 2):
                normalized.append(landmarks_list[i] - wrist_x)
                normalized.append(landmarks_list[i+1] - wrist_y)

            normalized = np.array(normalized)

            max_value = np.max(np.abs(normalized))
            if max_value != 0:
                normalized = normalized / max_value

            landmarks_array = normalized.reshape(1, 42)

            # -------- PREDICTION --------
            prediction = model.predict(landmarks_array, verbose=0)
            confidence = np.max(prediction)
            index = np.argmax(prediction)

            if confidence > 0.90:

                recent_predictions.append(index)

                if len(recent_predictions) > 15:
                    recent_predictions.pop(0)

                # Accept only if stable
                if recent_predictions.count(index) >= 10:

                    label = class_names[index]
                    current_time = time.time()

                    if current_time - last_time > delay:

                        if label != last_added_label:

                            # DIGITS
                            if label.isdigit():
                                expression += label

                            # OPERATORS
                            elif label in symbol_map:
                                symbol = symbol_map[label]

                                if symbol == '=':
                                    try:
                                        result = str(eval(expression))
                                    except:
                                        result = "Error"
                                    expression = ""
                                else:
                                    expression += symbol

                            # BACKSPACE
                            elif label == "backspace":
                                expression = expression[:-1]

                            # CLEAR
                            elif label == "clear":
                                expression = ""
                                result = ""

                            last_added_label = label
                            last_time = current_time

    # ---------------- UI DISPLAY ----------------
    cv2.rectangle(frame, (0, 0), (640, 120), (0, 0, 0), -1)

    cv2.putText(frame, f'Prediction: {label}', (10, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.putText(frame, f'Expression: {expression}', (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.putText(frame, f'Result: {result}', (10, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    cv2.imshow("AI Landmark Gesture Calculator", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
