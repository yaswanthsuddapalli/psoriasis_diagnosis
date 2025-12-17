
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import cv2
import keras
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


data_dir = r'E:\Capstone Project\psoriasis_diagnosis\PSORIASIS AND NORMAL SKIN'

# Load pre-trained ResNet50 model without the top layer
base_model = tf.keras.applications.ResNet50(weights='imagenet', include_top=False)
# Define data generators
image_datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1. / 255,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)


# Load validation data
val_data_loader = image_datagen.flow_from_directory(
    directory=data_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    subset='validation',
    shuffle=False
)

def predict_image(img_path, model_path='psoriasis_classifier.h5'):
    model = load_model(r'E:\Capstone Project\psoriasis_diagnosis\psoriasis_classifier.h5')
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    classes = list(val_data_loader.class_indices.keys())
    return classes[class_idx], prediction


def generate_gradcam(img_path, model_path='psoriasis_classifier.h5', layer_name='conv5_block3_out'):
    # Load model
    model = load_model(model_path)

    # Create a new model that maps input -> conv layer output -> predictions
    try:
        grad_model = keras.models.Model(inputs=model.input, outputs=[model.get_layer(layer_name).output, model.output])
    except ValueError:
        print(f"Error: Layer '{layer_name}' not found in model!")
        return

    # Load and preprocess image
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Compute gradients
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        class_idx = np.argmax(predictions[0])  # Get predicted class index
        loss = predictions[:, class_idx]

    grads = tape.gradient(loss, conv_outputs)

    if grads is None:
        print("Error: Gradient computation failed!")
        return

    # Fix: Compute mean along the correct axis
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]  # Remove batch dimension
    pooled_grads = pooled_grads.numpy()  # Convert to NumPy

    # Fix: Ensure the shapes match
    if pooled_grads.shape[0] != conv_outputs.shape[-1]:
        print("Error: Shape mismatch between pooled_grads and conv_outputs!")
        return

    conv_outputs = conv_outputs.numpy()  # Convert Tensor to NumPy
    for i in range(conv_outputs.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]

    # Generate heatmap
    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)  # ReLU operation
    heatmap /= np.max(heatmap)  # Normalize

    # Superimpose heatmap onto the image
    img = cv2.imread(img_path)
    img = cv2.resize(img, (224, 224))
    heatmap = cv2.resize(heatmap, (224, 224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    superimposed_img = cv2.addWeighted(img, 0.6, heatmap, 0.4, 0)

    plt.figure(figsize=(6, 6))
    plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
    plt.axis('off')
    plt.title('Grad-CAM Heatmap')
    plt.show()


# model = load_model(r'C:\Users\Administrator\Desktop\psoriasis_disease_detection\psoriasis_classifier.h5')
# for layer in model.layers:
#     # print(layer.name)

image_path = r'C:\Users\yaswa\Downloads\new.jpeg'  # =Replace with actual image path
generate_gradcam(image_path)