import os
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc

# Load trained model
MODEL_PATH = "psoriasis_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Check model input shape
print("✅ Model Input Shape:", model.input_shape)


# 1️⃣ Load test images with correct labels
def load_test_images(test_folder, target_size):
    if not os.path.exists(test_folder):
        print(f"❌ Error: The folder '{test_folder}' does not exist. Please create it and add test images.")
        exit()

    # Ensure we have two separate subfolders for labels
    normal_folder = os.path.join(test_folder, "Normal")
    psoriasis_folder = os.path.join(test_folder, "Psoriasis")  # Ensure correct folder name

    X_test, y_test = [], []

    for label, folder in [(0, normal_folder), (1, psoriasis_folder)]:
        if not os.path.exists(folder):
            print(f"⚠️ Warning: Folder '{folder}' not found! Skipping...")
            continue

        image_files = [f for f in os.listdir(folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        for file in image_files:
            img_path = os.path.join(folder, file)
            img = load_img(img_path, target_size=target_size)
            img_array = img_to_array(img) / 255.0  # Normalize
            X_test.append(img_array)
            y_test.append(label)  # Assign correct label

    if len(y_test) == 0:
        print("❌ Error: No test images found!")
        exit()

    return np.array(X_test), np.array(y_test)


# Set the test image folder path
TEST_FOLDER = "E:/Capstone Project/psoriasis_diagnosis/test_images"

# ✅ Get the correct target size from the model
target_size = (model.input_shape[1], model.input_shape[2])  # Extracts (150, 150)
X_test, y_test = load_test_images(TEST_FOLDER, target_size)  # ✅ Load test data

# ✅ Print total images in each category (AFTER loading)
print("Total Normal Images:", np.sum(np.array(y_test) == 0))
print("Total Psoriasis Images:", np.sum(np.array(y_test) == 1))

# ✅ Debugging: Print file paths & assigned labels
print("\nTest Image Paths & Labels:")
for i, label in enumerate(y_test):
    print(f"Image {i+1}: Label {label}")

# 2️⃣ Predict on test data
y_pred_probs = model.predict(X_test)
y_pred_classes = np.where(y_pred_probs > 0.5, 1, 0)  # Convert probabilities to binary classes

# ✅ Debugging: Print predicted labels
print("\nPredicted Labels:")
print(y_pred_classes)
print("Unique Predictions:", np.unique(y_pred_classes))  # Should show [0, 1]

# 3️⃣ Confusion Matrix
def plot_confusion_matrix(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])  # Force both classes
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['Normal', 'Psoriasis'], yticklabels=['Normal', 'Psoriasis'])
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.show()


# 4️⃣ Classification Report (Force both classes)
def print_classification_report(y_true, y_pred):
    report = classification_report(y_true, y_pred, target_names=['Normal', 'Psoriasis'], labels=[0, 1], zero_division=1)
    print("Classification Report:\n", report)


# 5️⃣ ROC Curve
def plot_roc_curve(y_true, y_pred_probs):
    if len(np.unique(y_true)) == 1:  # Avoid ROC curve errors when only one class is present
        print("⚠️ Not enough class variation to plot ROC curve.")
        return

    fpr, tpr, _ = roc_curve(y_true, y_pred_probs)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label='ROC curve (AUC = {:.2f})'.format(roc_auc))
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.show()


# ✅ Run Evaluations
print("\n--- Model Evaluation ---\n")
plot_confusion_matrix(y_test, y_pred_classes)
print_classification_report(y_test, y_pred_classes)
plot_roc_curve(y_test, y_pred_probs)
