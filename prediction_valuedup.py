import tensorflow as tf
import numpy as np
import cv2
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt
import seaborn as sns
import tempfile

# Load trained model
model = load_model('psoriasis_model.h5')


def predict_single_image(image):
    img = image.resize((150, 150))
    img_array = img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    return 'Psoriasis' if prediction > 0.5 else 'Normal'


def generate_gradcam(img_path, model_path, layer_name='conv5_block3_out'):
    model = load_model(model_path)
    try:
        grad_model = tf.keras.models.Model(inputs=model.input,
                                           outputs=[model.get_layer(layer_name).output, model.output])
    except ValueError:
        return None, None

    img = tf.keras.preprocessing.image.load_img(img_path, target_size=(224, 224))
    img_array = tf.keras.preprocessing.image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = np.argmax(predictions[0])
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)
    if grads is None:
        return None, None

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    pooled_grads = pooled_grads.numpy()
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

    # Fix: Convert heatmap to grayscale (2D) before using Seaborn
    gray_heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)

    plt.figure(figsize=(3, 5))
    sns.heatmap(gray_heatmap, cmap='jet', cbar=True)
    heatmap_cbar_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    plt.savefig(heatmap_cbar_temp.name, bbox_inches='tight')
    plt.close()

    return superimposed_img, heatmap_cbar_temp.name
