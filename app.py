
import streamlit as st
import numpy as np
import cv2
import tempfile
import os
import subprocess
import imageio_ffmpeg

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.vgg16 import preprocess_input


# --------------------------------
# Page configuration
# --------------------------------

st.set_page_config(
    page_title="Hand Gesture Recognition",
    page_icon="👋",
    layout="centered"
)

st.title("👋 Hand Gesture Recognition")

st.write(
    "Upload a hand gesture video and let the VGG16 model "
    "predict the gesture."
)


# --------------------------------
# Class names
# Must match LabelEncoder.classes_
# --------------------------------

classes = [
    "HELLO",
    "NO",
    "SORRY",
    "THANKYOU",
    "YES"
]


# --------------------------------
# Load trained model
# --------------------------------

@st.cache_resource
def load_trained_model():
    return load_model("hand_gesture_vgg16.keras")


try:
    model = load_trained_model()

except Exception as e:
    st.error(f"Could not load the trained model: {e}")
    st.stop()


# --------------------------------
# Convert video to browser-compatible MP4
# --------------------------------

def convert_video(input_path):

    output_path = input_path.rsplit(".", 1)[0] + "_converted.mp4"

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg_path,
        "-y",
        "-i", input_path,
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        output_path
    ]

    result = subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    if not os.path.exists(output_path) or os.path.getsize(output_path) == 0:
        raise ValueError("Video conversion failed.")

    return output_path


# --------------------------------
# Extract and preprocess frames
# --------------------------------

def extract_frames(video_path):

    frames = []

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return frames

    frame_count = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        # Same sampling interval used during training
        if frame_count % 10 == 0:

            resized = cv2.resize(
                frame,
                (224, 224)
            )

            rgb = cv2.cvtColor(
                resized,
                cv2.COLOR_BGR2RGB
            )

            processed = preprocess_input(
                rgb.astype(np.float32)
            )

            frames.append(processed)

        frame_count += 1

    cap.release()

    return frames


# --------------------------------
# Predict gesture
# --------------------------------

def predict_gesture(video_path):

    frames = extract_frames(video_path)

    if len(frames) == 0:
        return None, None, 0

    X = np.array(
        frames,
        dtype=np.float32
    )

    predictions = model.predict(
        X,
        verbose=0
    )

    # Average frame-level prediction probabilities
    average_predictions = np.mean(
        predictions,
        axis=0
    )

    predicted_index = np.argmax(
        average_predictions
    )

    predicted_gesture = classes[predicted_index]

    confidence = (
        average_predictions[predicted_index] * 100
    )

    return predicted_gesture, confidence, len(frames)


# --------------------------------
# Upload video
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload your gesture video",
    type=["mp4", "avi", "mov", "mkv"]
)


if uploaded_file is not None:

    original_path = None
    converted_path = None

    try:

        # Save uploaded video temporarily
        suffix = os.path.splitext(
            uploaded_file.name
        )[1]

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:

            temp_file.write(
                uploaded_file.getvalue()
            )

            original_path = temp_file.name

        # Convert uploaded video to H.264 MP4
        converted_path = convert_video(
            original_path
        )

        # Display converted video
        with open(converted_path, "rb") as video_file:

            video_bytes = video_file.read()

        st.video(
            video_bytes,
            format="video/mp4"
        )

        # Predict button
        if st.button(
            "Predict Gesture",
            type="primary"
        ):

            with st.spinner("Analyzing video..."):

                gesture, confidence, total_frames = predict_gesture(
                    original_path
                )

            if gesture is None:

                st.error(
                    "No frames could be extracted. "
                    "Please upload another video."
                )

            else:

                st.success("Prediction completed!")

                st.subheader("Predicted Gesture")

                st.markdown(
                    f"""
                    <h1 style="
                        text-align:center;
                        color:#16A36A;
                        font-size:55px;
                    ">
                        {gesture}
                    </h1>
                    """,
                    unsafe_allow_html=True
                )

                st.metric(
                    "Prediction Confidence",
                    f"{confidence:.2f}%"
                )

    except Exception as e:

        st.error(f"Error: {e}")

    finally:

        # Delete temporary files
        if original_path and os.path.exists(original_path):
            os.remove(original_path)

        if converted_path and os.path.exists(converted_path):
            os.remove(converted_path)

else:

    st.info(
        "Please upload a video to get started."
    )
