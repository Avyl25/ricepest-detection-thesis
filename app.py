import streamlit as st
import cv2
from ultralytics import YOLO
import time
import os
from datetime import datetime
from huggingface_hub import hf_hub_download
import numpy as np
import warnings
import logging

# ==============================
# Suppress Deprecation Warnings
# ==============================
warnings.filterwarnings("ignore", category=DeprecationWarning)
logging.getLogger("streamlit").setLevel(logging.ERROR)

# ==============================
# Streamlit Config
# ==============================
st.set_page_config(page_title="Pest Detection", layout="wide")
st.title("🪲 Pest Detection System (Grasshopper & Snail)")

# ==============================
# Load Hugging Face Model (Public Repo)
# ==============================
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="Avyl/snail-grasshopper_model",  # ✅ your Hugging Face repo
        filename="best.pt"                       # ✅ must match file in repo
    )
    model = YOLO(model_path)
    return model

model = load_model()

# ==============================
# Session State Defaults
# ==============================
if "cumulative_counts" not in st.session_state:
    st.session_state.cumulative_counts = {"Grasshopper": 0, "Snail": 0}
if "recording" not in st.session_state:
    st.session_state.recording = False

# ==============================
# Sidebar Controls
# ==============================
st.sidebar.header("🎥 Controls")

# ✅ Hide the IP camera input completely (fixed/private URL)
stream_url = "rtsp://yolov9:yolov9Detection@192.168.1.7:8080/h264_pcm.sdp"

if st.sidebar.button("▶ Start Recording"):
    st.session_state.recording = True
if st.sidebar.button("⏹ Stop Recording"):
    st.session_state.recording = False

# Folder for saved recordings
save_folder = "recorded_videos"
os.makedirs(save_folder, exist_ok=True)

# Placeholders
frame_placeholder = st.empty()
counts_placeholder = st.empty()
debug_placeholder = st.sidebar.empty()

# ==============================
# Helper: Safe check for boxes
# ==============================
def boxes_count(results_item):
    try:
        return len(results_item.boxes)
    except Exception:
        try:
            return results_item.boxes.xyxy.shape[0]
        except Exception:
            return 0

# ==============================
# Live Feed + Detection
# ==============================
if stream_url:
    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        st.error("⚠ Cannot open video stream. Check your URL.")
    else:
        video_writer = None
        clip_index = 0
        record_start_time = time.time()
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                st.error("⚠ Frame read failed (stream ended or not accessible).")
                break

            # Run detection
            results = model(frame, conf=0.45)

            # Initialize current-frame counters
            frame_counts = {"Grasshopper": 0, "Snail": 0}

            if results and boxes_count(results[0]) > 0:
                try:
                    cls_list = results[0].boxes.cls.int().cpu().numpy().tolist()
                except Exception:
                    cls_list = [int(x) for x in getattr(results[0].boxes, "cls", [])]

                for cls_idx in cls_list:
                    label = str(model.names[int(cls_idx)]).lower()
                    if "grass" in label:
                        frame_counts["Grasshopper"] += 1
                        st.session_state.cumulative_counts["Grasshopper"] += 1
                    elif "snail" in label:
                        frame_counts["Snail"] += 1
                        st.session_state.cumulative_counts["Snail"] += 1

            # Annotated frame
            try:
                annotated_frame = results[0].plot()
            except Exception:
                annotated_frame = frame

            # ------------------------------
            # Recording Logic
            # ------------------------------
            if st.session_state.recording and video_writer is None:
                height, width = annotated_frame.shape[:2]
                filename = os.path.join(
                    save_folder, f"record_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{clip_index}.avi"
                )
                video_writer = cv2.VideoWriter(filename, fourcc, fps, (width, height))
                record_start_time = time.time()
                st.sidebar.success(f"🎬 Recording started: {filename}")

            if video_writer is not None:
                write_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
                video_writer.write(write_frame)

                if time.time() - record_start_time >= 30:
                    video_writer.release()
                    clip_index += 1
                    record_start_time = time.time()
                    height, width = annotated_frame.shape[:2]
                    filename = os.path.join(
                        save_folder, f"record_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{clip_index}.avi"
                    )
                    video_writer = cv2.VideoWriter(filename, fourcc, fps, (width, height))
                    st.sidebar.info(f"💾 New clip saved: {filename}")

            if not st.session_state.recording and video_writer is not None:
                video_writer.release()
                video_writer = None
                st.sidebar.success("✅ Recording stopped & saved")

            # ------------------------------
            # Show Live Video + Counts
            # ------------------------------
            frame_placeholder.image(
                annotated_frame,
                channels="RGB",
                use_container_width=True  # ✅ no deprecation warning
            )

            counts_placeholder.markdown(
                f"""
                ### Pest Counts (Realtime & Cumulative)  
                - 🦗 Grasshoppers (current frame): **{frame_counts['Grasshopper']}**  
                - 🐌 Snails (current frame): **{frame_counts['Snail']}**  

                **Total detections since app start (cumulative):**  
                - 🦗 Grasshoppers: **{st.session_state.cumulative_counts['Grasshopper']}**  
                - 🐌 Snails: **{st.session_state.cumulative_counts['Snail']}**
                """
            )

            debug_placeholder.write(
                f"Detected classes: {cls_list if 'cls_list' in locals() else []}"
            )

            time.sleep(0.02)

        cap.release()
        if video_writer is not None:
            video_writer.release()
