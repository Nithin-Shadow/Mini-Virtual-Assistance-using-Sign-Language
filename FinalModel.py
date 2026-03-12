import pickle
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
import streamlit as st
import webbrowser
import time
import pyautogui
import os
import signal


def stop_current_app():
    current_pid = os.getpid()
    pyautogui.hotkey('ctrl', 'w')
    os.kill(current_pid, signal.SIGINT)

st.set_page_config(
    page_title="MVASL",
    page_icon=":rocket:",
    # layout="wide",
    initial_sidebar_state="expanded",  # Adjust the sidebar state as needed
)

st.header('Sign Language Character Detection', divider="rainbow")
st.header("")
data_dict = pickle.load(open('./data.pickle', 'rb'))
data = np.array(data_dict['data'])
labels = np.array(data_dict['labels'])

label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

button = st.toggle('Run project')
cap = cv2.VideoCapture(0)


window = ['stream0','stream1','stream2']
index = len(window)-1

c1,c2 = st.columns(2)
frame_placeholder= c1.empty()
frame_placeholder2 = c2.empty()
TA = st.empty()

model = tf.keras.models.load_model('./dl_model')
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
status = model.load_weights('./dl_model')
status.expect_partial()

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

if button:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.write("the video cap has ended")
            break

        while True:
            data_aux = []
            x_ = []
            y_ = []

            ret, frame = cap.read()

            H, W, _ = frame.shape
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            results = hands.process(frame_rgb)
            black_bg = np.zeros_like(frame)
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    right_hand_landmarks = hand_landmarks.landmark[:21]
                    mp_drawing.draw_landmarks(black_bg, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                              landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 0), thickness=4,
                                                                                           circle_radius=5),
                                              connection_drawing_spec=mp_drawing.DrawingSpec(color=(255, 255, 255),
                                                                                             thickness=4))
                for hand_landmarks in results.multi_hand_landmarks:
                    for i in range(len(hand_landmarks.landmark)):
                        x = hand_landmarks.landmark[i].x
                        y = hand_landmarks.landmark[i].y

                        x_.append(x)
                        y_.append(y)

                    for i in range(len(hand_landmarks.landmark)):
                        x = hand_landmarks.landmark[i].x
                        y = hand_landmarks.landmark[i].y
                        data_aux.append(x - min(x_))
                        data_aux.append(y - min(y_))
                        data_aux = data_aux[:42]

                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10

                x2 = int(max(x_) * W) - 10
                y2 = int(max(y_) * H) - 10

                prediction_probabilities = model.predict(np.asarray([data_aux]), verbose=0)
                true_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R',
                               'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z']
                predicted_class_index = np.argmax(prediction_probabilities)
                prediction_accuracy = prediction_probabilities[0][predicted_class_index]

                if prediction_accuracy > 0.98:
                    prediction = label_encoder.classes_[predicted_class_index]

                    cv2.rectangle(frame_gray, (x1 - 10, y1 - 10), (x2 + 25, y2 + 25), (0, 0, 0), 4)
                    cv2.putText(frame_gray, f"{prediction}", (x1, y1 - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)

                    cv2.rectangle(black_bg, (x1 - 10, y1 - 10), (x2 + 25, y2 + 25), (255, 255, 255), 4)
                    cv2.putText(black_bg, f"{prediction}", (x1, y1 - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)

                    frame_placeholder.image(frame_gray)
                    frame_placeholder2.image(black_bg)
                    TA.title(prediction)
                    if prediction == 'Y':
                        time.sleep(1)
                        if 'Y' not in window:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            TA.subheader(f'{prediction} is detected: opening YouTube....')
                            webbrowser.open("https://www.youtube.com")
                            window.append('Y')
                            index = (index + 1)

                    elif prediction == 'S':
                        time.sleep(1)
                        if 'S' not in window:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            TA.subheader(f'{prediction} is detected: opening YouTube Music....')
                            webbrowser.open("https://music.youtube.com/")
                            window.append('S')
                            index = (index + 1)

                    elif prediction == 'M':
                        time.sleep(1)
                        if 'M' not in window:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            TA.subheader(f'{prediction} is detected: opening Amazom Prime....')
                            webbrowser.open('https://www.primevideo.com/offers/nonprimehomepage/ref=dv_web_force_root')
                            window.append('M')
                            index = (index + 1)


                    elif prediction == 'W':
                        time.sleep(1)
                        if 'W' not in window:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            TA.subheader(f'{prediction} is detected: Opening Web WhatsApp....')
                            webbrowser.open('https://web.whatsapp.com/')
                            window.append('W')
                            index = (index + 1)

                    elif prediction == 'F':
                        time.sleep(1)
                        if 'F' not in window:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            TA.subheader(f'{prediction} is detected: Opening Web WhatsApp....')
                            webbrowser.open('https://www.facebook.com/')
                            window.append('F')
                            index = (index + 1)

                    elif prediction == 'Z':
                        if index >= 0 and len(window) > 1:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            time.sleep(1)
                            t = st.success("'Z' Detected! Switching to the next tab...")
                            pyautogui.hotkey('ctrl', 'tab')
                            index = (index + 1) % len(window)
                            # st.write(index, window[index])
                            time.sleep(1.5)
                            t.empty()

                    elif prediction == 'U':
                        # scroll down
                        pyautogui.scroll(-40)
                    elif prediction == 'A':
                        # scroll up
                        pyautogui.scroll(40)
                    elif prediction == 'K':
                        # maximize
                        pyautogui.hotkey('winleft', 'up')
                        time.sleep(1.5)
                    elif prediction == 'B':
                        # minimize
                        pyautogui.hotkey('winleft', 'down')
                        time.sleep(1.5)
                    elif prediction == 'C':
                        # decrease tab size
                        pyautogui.hotkey('ctrl', '-')
                        time.sleep(1)
                    elif prediction == 'I':
                        # increase tab size
                        pyautogui.hotkey('ctrl', '+')
                        time.sleep(1)
                    elif prediction == 'E':
                        # increase volume
                        pyautogui.press('volumeup')
                    elif prediction == 'O':
                        # increase volume
                        pyautogui.press('volumedown')
                    elif prediction == 'R':
                        if index > 0:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            time.sleep(1)
                            pyautogui.hotkey('ctrl', 'R')
                            time.sleep(1)
                    elif prediction == 'L':
                        if index > 0:
                            frame_placeholder.image(frame_gray)
                            frame_placeholder2.image(black_bg)
                            time.sleep(1)
                            t = st.success("'L' Detected! closing tab...")
                            pyautogui.hotkey('ctrl', 'w')
                            # st.write(window, index, window[index])
                            window.remove(window[index])
                            # st.write(window)
                            time.sleep(1.5)  # Sleep for 0.1 seconds
                            t.empty()
                            if index == len(window):
                                index = (index - 1)

                else:
                    TA.title(" ")
            frame_placeholder.image(frame_gray)
            frame_placeholder2.image(black_bg)
            if not button:
                cap.release()
                cv2.destroyAllWindows()
                break