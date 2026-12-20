"""Measures the saved model on the test images."""
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

test_images = ImageDataGenerator(rescale=1. / 255).flow_from_directory(
    "chest_xray/test",
    target_size=(224, 224),
    batch_size=32,
    class_mode="binary",
    shuffle=False,      # keeps predictions and labels in the same order
)

model = load_model("pneumonia_model.h5")
predicted = (model.predict(test_images).ravel() > 0.5).astype(int)
actual = test_images.classes

print("Accuracy:", round(float(np.mean(predicted == actual)), 4))
print(confusion_matrix(actual, predicted))
print(classification_report(actual, predicted, target_names=["Normal", "Pneumonia"]))
