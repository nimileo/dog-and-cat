import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model

IMG_SIZE = 224
MODEL_PATH = "models/cat_dog_mobilenetv2.h5"
DEFAULT_IMG = "data/test/image.jpg"  # put your photo here

CLASS_NAMES = ["cat", "dog"]  # 0, 1

def load_and_preprocess(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    return x

def predict(img_path):
    model = load_model(MODEL_PATH)
    x = load_and_preprocess(img_path)
    prob = model.predict(x)[0][0]
    label_index = int(prob >= 0.5)
    confidence = prob if label_index == 1 else 1 - prob
    label_name = CLASS_NAMES[label_index]

    print(f"Image: {img_path}")
    print(f"Prediction: {label_name} (confidence: {confidence:.2f})")

if __name__ == "__main__":
    if len(sys.argv) == 2:
        img_path = sys.argv[1]
    else:
        img_path = DEFAULT_IMG
        print(f"No image path provided, using default: {img_path}")
    predict(img_path)
