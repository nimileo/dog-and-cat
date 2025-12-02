# infer_pipeline.py (updated robust version)
import os
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2 as GeneralMobileNetV2,
    preprocess_input as general_preprocess,
    decode_predictions as general_decode_preds
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as spec_preprocess
from tensorflow.keras.models import load_model

# CONFIG
IMG_SIZE = 224
GENERAL_CONF_THRESH = 0.55   # trust general model if >= this (tuneable)
SPEC_CONF_THRESH = 0.70      # accept specialized prediction if >= this (tuneable)
TOP_K = 5
SPECIALIZED_MODEL_PATH = "models/cat_dog_mobilenetv2.h5"
TEST_IMAGE_DEFAULT = "data/test/image.jpg"

def load_img_array(img_path, target_size=(IMG_SIZE, IMG_SIZE)):
    img = image.load_img(img_path, target_size=target_size)
    arr = image.img_to_array(img)
    return arr

def make_gradcam_heatmap_for_model(img_tensor_preprocessed, model, last_conv_name="Conv_1"):
    from tensorflow.keras.layers import Conv2D, DepthwiseConv2D

    # find nested base model if present
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model) and 'mobilenet' in layer.name.lower():
            base_model = layer
            break
    if base_model is None:
        base_model = model

    # find last conv
    last_conv = None
    try:
        last_conv = base_model.get_layer(last_conv_name)
    except Exception:
        for layer in reversed(base_model.layers):
            if isinstance(layer, (Conv2D, DepthwiseConv2D)):
                last_conv = layer
                break
    if last_conv is None:
        raise RuntimeError("Could not find conv layer for Grad-CAM.")

    full_input = model.input if not isinstance(model.input, list) else model.inputs[0]
    grad_model = tf.keras.models.Model(inputs=full_input, outputs=[last_conv.output, model.output])

    img_tensor = tf.convert_to_tensor(img_tensor_preprocessed, dtype=tf.float32)
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_tensor, training=False)
        loss = predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_mean(tf.multiply(pooled_grads, conv_outputs), axis=-1)
    heatmap = np.maximum(heatmap, 0)
    heatmap /= (np.max(heatmap) + 1e-8)
    return heatmap.numpy()

def show_results(original_img_arr, main_text, extra_info=None, heatmap=None, overlay_alpha=0.4):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.title("Original")
    plt.axis("off")
    plt.imshow(original_img_arr.astype("uint8"))

    plt.subplot(1, 3, 2)
    if heatmap is None:
        plt.title("Result")
        plt.axis("off")
        plt.text(0.01, 0.3, main_text, fontsize=12, transform=plt.gca().transAxes)
        plt.gca().axis("off")
    else:
        plt.title("Grad-CAM Heatmap")
        plt.axis("off")
        plt.imshow(heatmap, cmap="jet")

    plt.subplot(1, 3, 3)
    if heatmap is None:
        plt.title("Extra info")
        plt.axis("off")
        if extra_info:
            plt.text(0.01, 0.01, "\n".join(extra_info), fontsize=10, transform=plt.gca().transAxes)
    else:
        plt.title("Overlay")
        plt.axis("off")
        plt.imshow(original_img_arr.astype("uint8"))
        heatmap_resized = tf.image.resize(heatmap[..., np.newaxis],
                                          (original_img_arr.shape[0], original_img_arr.shape[1])).numpy().squeeze()
        plt.imshow(heatmap_resized, cmap="jet", alpha=overlay_alpha)
    plt.tight_layout()
    plt.show()

def pipeline_predict(img_path):
    orig_arr = load_img_array(img_path, target_size=(IMG_SIZE, IMG_SIZE))

    # --- general model inference
    print("Loading general model (ImageNet MobileNetV2)...")
    general_model = GeneralMobileNetV2(weights="imagenet", include_top=True, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    x_gen = np.expand_dims(orig_arr.copy(), axis=0)
    x_gen = general_preprocess(x_gen)
    preds = general_model.predict(x_gen)
    top = general_decode_preds(preds, top=TOP_K)[0]
    top_info = [f"{i+1}. {t[1]} ({t[2]:.3f})" for i, t in enumerate(top)]
    print("General top predictions:")
    for t in top_info:
        print(" ", t)

    # detect if any top-K appears to be cat/dog by substring (broad)
    found = False
    found_label = None
    found_conf = 0.0
    for _, desc, prob in top:
        desc_l = desc.lower()
        if "cat" in desc_l or "kitten" in desc_l:
            found = True; found_label = "cat"; found_conf = float(prob); break
        if "dog" in desc_l or "puppy" in desc_l:
            found = True; found_label = "dog"; found_conf = float(prob); break
    # NOTE: many dog breeds don't contain 'dog' in the description -> caught by specialized model later

    # load specialized model if exists
    spec_exists = os.path.exists(SPECIALIZED_MODEL_PATH)
    spec_model = None
    if spec_exists:
        spec_model = load_model(SPECIALIZED_MODEL_PATH)

    # --- specialized model inference (always run if model exists)
    spec_label = None
    spec_confidence = 0.0
    spec_raw = None
    if spec_model:
        x_spec = np.expand_dims(orig_arr.copy(), axis=0)
        x_spec = spec_preprocess(x_spec)
        raw = float(spec_model.predict(x_spec)[0][0])
        spec_raw = raw
        idx = int(raw >= 0.5)
        spec_label = "dog" if idx == 1 else "cat"
        spec_confidence = raw if idx == 1 else 1 - raw
        print(f"Specialized model: raw={raw:.4f}  -> {spec_label} (conf={spec_confidence:.4f})")

    # --- decision logic
    # 1) If general found cat/dog confidently -> use specialized (if available) and show Grad-CAM
    if found and found_conf >= GENERAL_CONF_THRESH and spec_model:
        print(f"General suggests '{found_label}' (conf={found_conf:.3f}) >= {GENERAL_CONF_THRESH}; using specialized model result.")
        try:
            heatmap = make_gradcam_heatmap_for_model(np.expand_dims(orig_arr.copy(), axis=0), spec_model)
        except Exception as e:
            print("Grad-CAM failed:", e)
            heatmap = None
        main_text = f"{spec_label} (specialized)  conf={spec_confidence:.3f}"
        show_results(orig_arr, main_text, extra_info=top_info, heatmap=heatmap)
        return

    # 2) Else if specialized is confident enough -> accept it and show Grad-CAM
    if spec_model and spec_confidence >= SPEC_CONF_THRESH:
        print(f"Specialized confident ({spec_confidence:.3f} >= {SPEC_CONF_THRESH}). Accepting specialized label.")
        try:
            heatmap = make_gradcam_heatmap_for_model(np.expand_dims(orig_arr.copy(), axis=0), spec_model)
        except Exception as e:
            print("Grad-CAM failed:", e)
            heatmap = None
        main_text = f"{spec_label} (specialized)  conf={spec_confidence:.3f}"
        show_results(orig_arr, main_text, extra_info=top_info, heatmap=heatmap)
        return

    # 3) Otherwise, fallback -> show general model top-k and say "not confident"
    print("Neither model is confident that this is cat/dog. Returning general model top predictions.")
    main_text = f"Top-general: {top[0][1]} ({top[0][2]:.3f})"
    show_results(orig_arr, main_text, extra_info=top_info, heatmap=None)
    return

if __name__ == "__main__":
    if len(sys.argv) == 2:
        img = sys.argv[1]
    else:
        img = TEST_IMAGE_DEFAULT
        print(f"No image path provided. Using default: {img}")

    if not os.path.exists(img):
        print("Image not found:", img)
        sys.exit(1)

    pipeline_predict(img)
