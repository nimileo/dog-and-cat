import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

IMG_SIZE = 224
MODEL_PATH = "models/cat_dog_mobilenetv2.h5"
TEST_IMAGE_PATH = "data/test/image.jpg"


def load_image_for_gradcam(img_path):
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_expanded = np.expand_dims(img_array, axis=0)
    img_preprocessed = preprocess_input(img_expanded)
    return img_array, img_preprocessed


def build_clean_model_with_conv_output(saved_model):
    """
    1) Find nested base model (MobileNetV2) inside the loaded model.
    2) Find its last Conv2D layer.
    3) Build a *new* clean model: Input -> base_model -> GAP -> Dropout -> Dense
    4) Also expose the last conv layer output for Grad-CAM.
    """

    # 1. Find base model (MobileNetV2) inside the top-level model
    base_model = None
    for layer in saved_model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        raise ValueError("Could not find base model (e.g., MobileNetV2) inside the main model.")

    # 2. Find last Conv2D layer name
    last_conv_layer = None
    for layer in reversed(base_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_layer = layer
            break

    if last_conv_layer is None:
        raise ValueError("Could not find a Conv2D layer in the base model.")

    print(f"Using base model: {base_model.name}")
    print(f"Last conv layer for Grad-CAM: {last_conv_layer.name}")

    # 3. Build a fresh input and pass it through base_model & top layers
    new_input = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))

    # Run new_input through the *same* base_model instance (weights reused)
    x = base_model(new_input, training=False)

    # Take conv output AFTER we've run base_model on the new input
    conv_output = base_model.get_layer(last_conv_layer.name).output

    # Reuse the top layers from the saved model by name
    gap_layer = saved_model.get_layer("global_average_pooling2d")
    dropout_layer = saved_model.get_layer("dropout")
    dense_layer = saved_model.get_layer("dense")

    x = gap_layer(x)
    x = dropout_layer(x)
    preds = dense_layer(x)

    clean_model = tf.keras.Model(new_input, preds)

    return clean_model, new_input, conv_output


def make_gradcam_heatmap(img_array_preprocessed, saved_model):
    # Rebuild a clean model and get tensors we need
    clean_model, new_input, conv_output = build_clean_model_with_conv_output(saved_model)

    # Grad model: same input -> (conv feature maps, final predictions)
    grad_model = tf.keras.Model(
        inputs=new_input,
        outputs=[conv_output, clean_model.output]
    )

    img_tensor = tf.convert_to_tensor(img_array_preprocessed)

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        # Binary classifier → single sigmoid output
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)

    # Normalize heatmap
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (np.max(heatmap) + 1e-8)
    return heatmap.numpy()


def display_gradcam(original_img_array, heatmap, alpha=0.4):
    plt.figure(figsize=(10, 4))

    # Original
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.axis("off")
    plt.imshow(original_img_array.astype("uint8"))

    # Heatmap
    plt.subplot(1, 3, 2)
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")
    plt.imshow(heatmap, cmap="jet")

    # Overlay
    heatmap_resized = tf.image.resize(
        heatmap[..., np.newaxis],
        (original_img_array.shape[0], original_img_array.shape[1])
    ).numpy().squeeze()

    plt.subplot(1, 3, 3)
    plt.title("Overlay")
    plt.axis("off")
    plt.imshow(original_img_array.astype("uint8"))
    plt.imshow(heatmap_resized, cmap="jet", alpha=alpha)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("Loading model...")
    saved_model = load_model(MODEL_PATH)

    print(f"Loading image: {TEST_IMAGE_PATH}")
    original_img_array, img_preprocessed = load_image_for_gradcam(TEST_IMAGE_PATH)

    print("Computing Grad-CAM...")
    heatmap = make_gradcam_heatmap(img_preprocessed, saved_model)

    print("Displaying Grad-CAM...")
    display_gradcam(original_img_array, heatmap)
