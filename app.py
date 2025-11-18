import gradio as gr
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from collections import deque
import time
import sqlite3
import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
import os
import plotly.express as px

# -----------------------------
# Load environment
# -----------------------------
load_dotenv()
GEMINI_KEY = os.getenv("GOOGLE_API_KEY")

# -----------------------------
# Emotion labels + tone mapping
# -----------------------------
EMOTIONS = ["Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"]

TONE_MAP = {
    "Angry":"Please respond calmly in a de-escalating tone. ",
    "Disgust":"Please respond in a neutral calming tone. ",
    "Fear":"Please respond in a safe, reassuring tone. ",
    "Happy":"Please respond cheerfully and positively. ",
    "Sad":"Please respond gently and empathetically. ",
    "Surprise":"Please respond with interest and enthusiasm. ",
    "Neutral":"Please respond in a neutral helpful tone. "
}

DETECT_SECONDS = 4
SMOOTH_WINDOW = 7

# -----------------------------
# Database handling
# -----------------------------
DB = "emotion_chat_logs.db"

def init_db():
    conn = sqlite3.connect(DB, check_same_thread=False)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS logs(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts DATETIME DEFAULT CURRENT_TIMESTAMP,
            emotion TEXT,
            confidence REAL,
            user_text TEXT,
            bot_text TEXT
        )
    """)
    conn.commit()
    return conn

conn = init_db()

def log_interaction(em, conf, user_text, bot_text):
    c = conn.cursor()
    c.execute("INSERT INTO logs(emotion, confidence, user_text, bot_text) VALUES (?,?,?,?)",
              (em, float(conf), user_text, bot_text))
    conn.commit()


def load_logs():
    return pd.read_sql_query("SELECT * FROM logs ORDER BY ts DESC", conn)


def clear_logs():
    c = conn.cursor()
    c.execute("DELETE FROM logs")
    conn.commit()
    return "Logs cleared successfully!"


# -----------------------------
# Load face cascade + Keras model
# -----------------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
model = keras.models.load_model("EmotionAwareModel.keras")

emotion_buffer = deque(maxlen=SMOOTH_WINDOW)


# -----------------------------
# Helpers
# -----------------------------
def preprocess_face(gray_face):
    face_resized = cv2.resize(gray_face, (48,48)).astype("float32")
    face_resized = face_resized.reshape(1,48,48,1)
    face_tensor = tf.convert_to_tensor(face_resized, dtype=tf.float32)
    face_rgb = tf.image.grayscale_to_rgb(face_tensor)
    return face_rgb.numpy()


def detect_emotion():
    emotion_buffer.clear()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return "Neutral", 0.0, None

    start_time = time.time()
    last_frame = None
    final_conf = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_small = cv2.resize(frame, (640,480))
        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5)

        if len(faces) > 0:
            x,y,w,h = max(faces, key=lambda r:r[2]*r[3])
            roi = gray[y:y+h, x:x+w]
            inp = preprocess_face(roi)

            preds = model.predict(inp, verbose=0)[0]
            emotion_id = int(np.argmax(preds))
            final_conf = float(np.max(preds))

            emotion_buffer.append(emotion_id)

            cv2.rectangle(frame_small,(x,y),(x+w,y+h),(0,255,0),2)
            label = EMOTIONS[emotion_id]
            cv2.putText(frame_small, f"{label} ({final_conf:.2f})",
                        (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.9, (255,255,255), 2)

        last_frame = frame_small.copy()

        if time.time() - start_time >= DETECT_SECONDS:
            break

    cap.release()

    if len(emotion_buffer) == 0:
        return "Neutral", 0.0, last_frame

    final_id = max(set(emotion_buffer), key=emotion_buffer.count)
    return EMOTIONS[final_id], final_conf, last_frame


# -----------------------------
# Emotion Query Handler
# -----------------------------
def handle_emotion_query(text, cur_emotion, conf):
    t = text.lower()

    if "my emotion" in t or "how am i feeling" in t or "current emotion" in t:
        return f"Your current detected emotion is **{cur_emotion}** with confidence **{conf:.2f}**."

    if "am i" in t and any(e.lower() in t for e in EMOTIONS):
        for e in EMOTIONS:
            if e.lower() in t:
                if e == cur_emotion:
                    return f"Yes, you're currently detected as **{e}**."
                else:
                    return f"No, you're currently **{cur_emotion}**, not {e}."
    return None


# -----------------------------
# Chat generator
# -----------------------------
def chat(user_text, emotion, conf, history):
    special = handle_emotion_query(user_text, emotion, conf)
    if special:
        history.append(("You", user_text))
        history.append(("Bot", special))
        log_interaction(emotion, conf, user_text, special)
        return history, history

    tone = TONE_MAP[emotion]
    prompt = tone + "\nUser: " + user_text + "\nAssistant:"

    try:
        genai.configure(api_key=GEMINI_KEY)
        model_g = genai.GenerativeModel("gemini-2.5-flash")
        resp = model_g.generate_content(prompt)
        reply = resp.text.strip()
    except:
        reply = tone + user_text

    history.append(("You", user_text))
    history.append(("Bot", reply))
    log_interaction(emotion, conf, user_text, reply)

    return history, history


# -----------------------------
# Gradio Interface (Tabs)
# -----------------------------
with gr.Blocks(theme=gr.themes.Soft()) as demo:

    gr.Markdown("<h1>🎭 Emotion-Aware Chatbot (Gradio)</h1>")

    with gr.Tabs():

        # ---------------------------------------------------
        # TAB 1: CHAT + EMOTION DETECTION
        # ---------------------------------------------------
        with gr.Tab("💬 Chat & Emotion"):

            emotion_state = gr.State("Neutral")
            conf_state = gr.State(0.0)
            snapshot_state = gr.State(None)
            chat_history_state = gr.State([])

            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### 📷 Detect Emotion")
                    detect_btn = gr.Button("Start 4-sec Detection")
                    snapshot_out = gr.Image(label="Snapshot")
                    emotion_out = gr.Textbox(label="Detected Emotion")
                    conf_out = gr.Number(label="Confidence")

                with gr.Column(scale=1):
                    gr.Markdown("### 💬 Chat")
                    chatbot = gr.Chatbot(label="Emotion-Aware Chatbot")
                    chat_input = gr.Textbox(label="Type your message")
                    send_btn = gr.Button("Send")

            detect_btn.click(
                fn=lambda: (*detect_emotion(),) + detect_emotion(),
                outputs=[emotion_out, conf_out, snapshot_out,
                         emotion_state, conf_state, snapshot_state]
            )

            send_btn.click(
                fn=chat,
                inputs=[chat_input, emotion_state, conf_state, chat_history_state],
                outputs=[chat_history_state, chatbot]
            ).then(
                lambda: "",
                None,
                chat_input
            )

        # ---------------------------------------------------
        # TAB 2: LOGS & ANALYTICS
        # ---------------------------------------------------
        with gr.Tab("📊 Logs & Analytics"):

            logs_out = gr.Dataframe(label="Logs", interactive=False)
            plot_out = gr.Plot(label="Emotion Frequency Chart")
            refresh_btn = gr.Button("Refresh Logs")
            download_btn = gr.DownloadButton(label="Download Logs CSV")
            clear_btn = gr.Button("Clear Logs")
            clear_msg = gr.Textbox(label="Clear Log Status")

            def load_logs_ui():
                logs = load_logs()
                if len(logs) == 0:
                    fig = px.bar(title="No Data Yet")
                else:
                    df_counts = logs["emotion"].value_counts().reset_index()
                    df_counts.columns = ["emotion", "count"]
                    fig = px.bar(df_counts, x="emotion", y="count", title="Emotion Frequency")
                return logs, fig, logs.to_csv(index=False)

            refresh_btn.click(
                fn=load_logs_ui,
                outputs=[logs_out, plot_out, download_btn]
            )

            clear_btn.click(
                fn=clear_logs,
                outputs=[clear_msg]
            )


demo.launch()
