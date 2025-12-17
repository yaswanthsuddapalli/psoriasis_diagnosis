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

# Load your trained model
loaded_model = tf.keras.models.load_model('psoriasis_model.h5')


def generate_gradcam(img_path, model_path, layer_name='conv5_block3_out'):
    model = tf.keras.models.load_model(model_path)
    try:
        grad_model = keras.models.Model(inputs=model.input, outputs=[model.get_layer(layer_name).output, model.output])
    except ValueError:
        st.error(f"Error: Layer '{layer_name}' not found in model!")
        return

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
        return

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads.numpy()

    if pooled_grads.shape[0] != conv_outputs.shape[-1]:
        st.error("Error: Shape mismatch between pooled_grads and conv_outputs!")
        return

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


st.title("Psoriasis Detection App")
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        image.save(temp.name)
        prediction = predict_single_image(loaded_model, image)
        st.write(f"### Prediction: {prediction}")

        heatmap_image = generate_gradcam(temp.name, model_path= 'psoriasis_classifier_heat_map.h5')
        if heatmap_image is not None:
            st.image(heatmap_image, caption="Grad-CAM Heatmap", use_column_width=True)