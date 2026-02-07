import streamlit as st
import numpy as np
from PIL import Image
from mtcnn import MTCNN
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from huggingface_hub import hf_hub_download

# Download the model file from Hugging Face Hub
model_path = hf_hub_download(
    repo_id="RamaAI/Emotion_detection",   # Hugging Face model repo
    filename="efficientnet_emotion_model_finetuned.h5"  # the file  uploaded
)

# Load the model
model = load_model(model_path)








# ✅ Load your trained EfficientNetB0 model
#model = load_model(r"C:\Users\Rama Kumar\Downloads\efficientnet_emotion_model_finetuned.h5")
class_names = ['angry','disgust','fear','happy','neutral','sad','surprise']

st.title("Webcam Face Capture + Emotion Detection (EfficientNetB0)")

# Step 1: Capture photo from webcam
img_file_buffer = st.camera_input("Take a picture")

if img_file_buffer is not None:
    # Step 2: Convert to numpy array
    image = Image.open(img_file_buffer).convert("RGB")
    img_array = np.array(image)

    # Step 3: Initialize MTCNN detector
    detector = MTCNN()

    # Step 4: Detect faces
    results = detector.detect_faces(img_array)

    if results:
        # Take the first detected face
        x, y, w, h = results[0]['box']
        face_roi = img_array[y:y+h, x:x+w]

        st.subheader("Detected Face")
        st.image(face_roi, caption="Cropped face", channels="RGB")

        # Step 5: Preprocess cropped face for EfficientNetB0
        face_resized = cv2.resize(face_roi, (128, 128))
        img_array = face_resized.astype("float32")

        # ✅ Apply EfficientNet preprocessing
        img_array = preprocess_input(img_array)

        # ✅ Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)  # shape (1,128,128,3)

        # Step 6: Predict emotion
        prediction = model.predict(img_array)
        predicted_class = class_names[np.argmax(prediction)]

        # Step 7: Display results
        st.subheader("Emotion Prediction")
        st.image(face_resized, caption=f"Prediction: {predicted_class}", channels="RGB", width=150)

        st.write("Confidence scores:")
        for cls, score in zip(class_names, prediction[0]):
            st.write(f"{cls}: {score:.4f}")

    else:
        st.warning("No face detected. Try again with better lighting or positioning.")