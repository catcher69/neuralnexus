import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import sqlite3
import pandas as pd
import plotly.express as px
from datetime import datetime
import tempfile

st.set_page_config(page_title="DisasterVision AI", layout="wide")

MODEL_PATH = "disaster_model.h5"

CLASS_NAMES = [
    "Cyclone",
    "Earthquake",
    "Flood",
    "Fire",
    "Landslide",
    "Urban Disaster"
]

DISPATCH_MAP = {
    "Fire": "Fire Brigade",
    "Flood": "Flood Rescue Team",
    "Earthquake": "Ambulance + Rescue Unit",
    "Landslide": "Mountain Rescue Team",
    "Cyclone": "Emergency Evacuation Team",
    "Urban Disaster": "Disaster Response Unit"
}


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


model = load_model()


conn = sqlite3.connect("incidents.db", check_same_thread=False)
cursor = conn.cursor()

cursor.execute("""
CREATE TABLE IF NOT EXISTS incidents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT,
    disaster_type TEXT,
    confidence REAL,
    severity TEXT,
    dispatched_team TEXT
)
""")
conn.commit()


def get_severity(conf):
    if conf > 0.90:
        return "Critical"
    if conf > 0.75:
        return "High"
    if conf > 0.50:
        return "Medium"
    return "Low"


def predict_frame(frame):
    img = cv2.resize(frame, (224, 224))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img, verbose=0)[0]

    idx = np.argmax(preds)
    conf = float(preds[idx])

    return CLASS_NAMES[idx], conf


def log_incident(disaster, confidence, severity, team):
    cursor.execute("""
    INSERT INTO incidents (timestamp, disaster_type, confidence, severity, dispatched_team)
    VALUES (?, ?, ?, ?, ?)
    """, (
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        disaster,
        confidence,
        severity,
        team
    ))
    conn.commit()


st.title("🚨 DisasterVision AI")
st.subheader("Real-Time Disaster Detection & Emergency Response System")

mode = st.sidebar.selectbox(
    "Choose Input Mode",
    ["Image Upload", "Video Upload", "Webcam", "Dashboard"]
)


if mode == "Image Upload":
    uploaded_file = st.file_uploader("Upload Disaster Image", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        disaster, conf = predict_frame(frame_rgb)
        severity = get_severity(conf)
        team = DISPATCH_MAP[disaster]

        log_incident(disaster, conf, severity, team)

        st.image(frame_rgb, caption="Uploaded Image", use_container_width=True)

        st.success(f"Detected Disaster: {disaster}")
        st.metric("Confidence", f"{conf:.2%}")
        st.metric("Severity", severity)
        st.metric("Dispatch Team", team)

        if conf > 0.85:
            st.error(f"🚨 Critical Alert: {disaster} Detected. {team} Notified.")


elif mode == "Video Upload":
    uploaded_video = st.file_uploader("Upload Disaster Video", type=["mp4", "avi", "mov"])

    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        cap = cv2.VideoCapture(tfile.name)

        frame_window = st.image([])

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            disaster, conf = predict_frame(rgb)
            severity = get_severity(conf)
            team = DISPATCH_MAP[disaster]

            cv2.putText(
                frame,
                f"{disaster} {conf:.2%}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            frame_window.image(frame, channels="BGR")

        cap.release()


elif mode == "Webcam":
    run = st.checkbox("Start Webcam")

    frame_window = st.image([])

    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()

        if not ret:
            st.error("Unable to access webcam.")
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        disaster, conf = predict_frame(rgb)
        severity = get_severity(conf)
        team = DISPATCH_MAP[disaster]

        cv2.putText(
            frame,
            f"{disaster} {conf:.2%}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        frame_window.image(frame, channels="BGR")

        if conf > 0.85:
            st.error(f"🚨 Critical Alert: {disaster} Detected. {team} Notified.")

    cap.release()


elif mode == "Dashboard":
    df = pd.read_sql_query("SELECT * FROM incidents", conn)

    st.subheader("Incident History")
    st.dataframe(df, use_container_width=True)

    if not df.empty:
        freq_fig = px.bar(
            df["disaster_type"].value_counts().reset_index(),
            x="index",
            y="disaster_type",
            labels={"index": "Disaster Type", "disaster_type": "Count"},
            title="Disaster Frequency"
        )

        sev_fig = px.pie(
            df,
            names="severity",
            title="Severity Distribution"
        )

        st.plotly_chart(freq_fig, use_container_width=True)
        st.plotly_chart(sev_fig, use_container_width=True)
