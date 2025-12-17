import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image
import tempfile
import matplotlib.pyplot as plt
import keras
from tensorflow.keras.models import load_model
from fpdf import FPDF
from datetime import datetime

# Load your trained model
loaded_model = tf.keras.models.load_model('psoriasis_model.h5')

# Streamlit UI Enhancements
st.set_page_config(page_title="Psoriasis Diagnosis App", layout="centered")
st.title("🔬 Psoriasis Diagnosis System")
st.markdown("""
    **Welcome to the Psoriasis Detection App!** This AI-powered tool helps in identifying Psoriasis from skin images. 
    Upload an image and receive an instant diagnosis along with a heatmap (if applicable).

    ### 📌 About Psoriasis:
    - **Psoriasis** is a chronic autoimmune skin condition causing red, scaly patches.
    - It affects millions worldwide and requires medical attention.
    - Early detection and treatment can help manage symptoms effectively.

    👉 **Upload your image to begin diagnosis.**
""")


def generate_gradcam(img_path, model_path, layer_name='conv5_block3_out'):
    model = tf.keras.models.load_model(model_path)
    try:
        grad_model = keras.models.Model(inputs=model.input, outputs=[model.get_layer(layer_name).output, model.output])
    except ValueError:
        st.error(f"Error: Layer '{layer_name}' not found in model!")
        return None

    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = np.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        st.error("Error: Gradient computation failed!")
        return None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads.numpy()

    if pooled_grads.shape[0] != conv_outputs.shape[-1]:
        st.error("Error: Shape mismatch between pooled_grads and conv_outputs!")
        return None

    conv_outputs = conv_outputs.numpy()
    for i in range(conv_outputs.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)

    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    return superimposed_img


def predict_single_image(model, image):
    img = image.resize((150, 150))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    return 'Psoriasis' if prediction > 0.5 else 'Normal'


def generate_pdf(name, age, gender, diagnosis, input_img_path, heatmap_img_path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", style='B', size=16)
    pdf.cell(200, 10, txt="Psoriasis Diagnosis Report", ln=True, align='C')
    pdf.ln(10)

    pdf.set_font("Arial", size=12)
    pdf.cell(50, 10, txt="Name:", border=1)
    pdf.cell(140, 10, txt=name, border=1, ln=True)
    pdf.cell(50, 10, txt="Age:", border=1)
    pdf.cell(140, 10, txt=age, border=1, ln=True)
    pdf.cell(50, 10, txt="Gender:", border=1)
    pdf.cell(140, 10, txt=gender, border=1, ln=True)
    pdf.cell(50, 10, txt="Diagnosis:", border=1)
    pdf.cell(140, 10, txt=diagnosis, border=1, ln=True)
    pdf.cell(50, 10, txt="Date:", border=1)
    pdf.cell(140, 10, txt=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), border=1, ln=True)

    pdf.ln(10)
    pdf.cell(200, 10, txt="Input Image", ln=True, align='C')
    pdf.ln(5)
    pdf.image(input_img_path, x=50, w=100)
    pdf.ln(55)

    if diagnosis == 'Psoriasis' and heatmap_img_path:
        pdf.cell(200, 10, txt="Heatmap Image", ln=True, align='C')
        pdf.ln(5)
        pdf.image(heatmap_img_path, x=50, w=100)
        pdf.ln(55)

    temp_pdf = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    pdf.output(temp_pdf.name)
    return temp_pdf.name


uploaded_file = st.file_uploader("📂 Upload a skin image for diagnosis", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    name = st.text_input("👤 Enter Name")
    age = st.text_input("📅 Enter Age")
    gender = st.radio("⚥ Select Gender", ('Male', 'Female', 'Other'))

    if st.button("🔍 Diagnose"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
            image.save(temp.name)
            prediction = predict_single_image(loaded_model, image)
            st.subheader(f"🩺 Prediction: {prediction}")

            heatmap_image = None
            heatmap_img_path = None
            if prediction == 'Psoriasis':
                heatmap_image = generate_gradcam(temp.name, model_path='psoriasis_classifier_heat_map.h5')
                if heatmap_image is not None:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as heatmap_temp:
                        cv2.imwrite(heatmap_temp.name, heatmap_image)
                        heatmap_img_path = heatmap_temp.name
                    st.image(heatmap_image, caption="🛑 Grad-CAM Heatmap", use_column_width=True)

            report_path = generate_pdf(name, age, gender, prediction, temp.name, heatmap_img_path)
            with open(report_path, "rb") as file:
                st.download_button(label="📥 Download Diagnosis Report", data=file, file_name="diagnosis_report.pdf",
                                   mime="application/pdf")
