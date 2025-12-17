import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Set random seed for reproducibility

tf.random.set_seed(42)

# Define data directory
data_dir = r'E:\Capstone Project\psoriasis_diagnosis\PSORIASIS AND NORMAL SKIN'

# Define Image Data Generator for Training and Validation
def create_datagen():
    return ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

# Prepare data loaders
def load_data(data_dir, subset, shuffle=True):
    return create_datagen().flow_from_directory(
        directory=data_dir,
        target_size=(150, 150),
        batch_size=32,
        class_mode='binary',
        subset=subset,
        shuffle=shuffle
    )

train_loader = load_data(data_dir, subset='training', shuffle=True)
val_loader = load_data(data_dir, subset='validation', shuffle=False)

# Define a simple CNN model for binary classification
def build_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3), kernel_regularizer=tf.keras.regularizers.l2(0.01)),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Conv2D(64, (3, 3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Conv2D(128, (3, 3), activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.01)),
        MaxPooling2D((2, 2)),
        Dropout(0.25),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

model = build_model()

# Train the model
history = model.fit(
    train_loader,
    validation_data=val_loader,
    epochs=20
)

# Save the trained model
model.save('psoriasis_model.h5')

# Load the previously saved model
loaded_model = tf.keras.models.load_model('psoriasis_model.h5')

# Function to predict a single image
def predict_single_image(model, image_path):
    img = load_img(image_path, target_size=(150, 150))
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize the image
    prediction = model.predict(img_array)
    return 'Psoriasis' if prediction > 0.5 else 'Normal'

# Evaluate model on test data
test_loss, test_acc = model.evaluate(val_loader, verbose=2)
print('\nTest accuracy:', test_acc)

# Predictions and Metrics
test_pred_prob = model.predict(val_loader)
test_pred = (test_pred_prob > 0.5).astype(int).flatten()  # Convert probabilities to binary predictions

true_labels = val_loader.classes
print(classification_report(true_labels, test_pred, target_names=['Normal', 'Psoriasis']))

# Confusion Matrix
confusion_mtx = confusion_matrix(true_labels, test_pred)
plt.figure(figsize=(8, 6))
plt.imshow(confusion_mtx, interpolation='nearest', cmap=plt.cm.Blues)
plt.title('Confusion Matrix')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Normal', 'Psoriasis'], rotation=45)
plt.yticks(tick_marks, ['Normal', 'Psoriasis'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.tight_layout()
plt.show()

# Example usage of prediction

