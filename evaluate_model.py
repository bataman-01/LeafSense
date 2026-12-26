
import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATASET_DIR = "dataset"
TEST_DIR = os.path.join(DATASET_DIR, "test")
MODEL_PATH = "final_plant_disease_model001.keras"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Load the saved model
# Reuse the app's loader, which handles the Keras version mismatch.
from final import model
print("Model loaded:", MODEL_PATH)
print("Model output:", model.output_shape)

# Load labelled test images
test_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False,
)

class_names = test_ds.class_names

# EfficientNetB0's standard preprocessing
def preprocess(images, labels):
    images = tf.keras.applications.efficientnet.preprocess_input(images)
    return images, labels

test_ds = test_ds.map(preprocess)

true_labels = []
pred_labels = []

for images, labels in test_ds:
    probabilities = model.predict(images, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    true_labels.extend(labels.numpy())
    pred_labels.extend(predictions)

true_labels = np.array(true_labels)
pred_labels = np.array(pred_labels)

print("\nTest images:", len(true_labels))
print(f"Test accuracy: {accuracy_score(true_labels, pred_labels):.4%}")

print("\nClassification report:")
print(classification_report(
    true_labels,
    pred_labels,
    labels=np.arange(len(class_names)),
    target_names=class_names,
    zero_division=0,
))

print("\nConfusion matrix:")
print(confusion_matrix(
    true_labels,
    pred_labels,
    labels=np.arange(len(class_names)),
))

# Show what the model predicts for true Tomato Leaf Mold images
row = confusion_matrix(true_labels, pred_labels,
                       labels=np.arange(len(class_names)))[
    class_names.index("Tomato___Leaf_Mold")]
print("\nTrue Leaf Mold images were predicted as:")
for i in np.argsort(row)[::-1]:
    if row[i]:
        print(f"  {class_names[i]}: {row[i]}")
