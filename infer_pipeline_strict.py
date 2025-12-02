# infer_pipeline_strict.py
import os, sys, numpy as np, tensorflow as tf, matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import (
    MobileNetV2 as GeneralMobileNetV2,
    preprocess_input as general_preprocess,
    decode_predictions as general_decode_preds
)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as spec_preprocess
from tensorflow.keras.models import load_model

IMG_SIZE = 224
GENERAL_CONF_THRESH = 0.70   # require strong general confidence for cat/dog
SPEC_CONF_THRESH = 0.75      # require specialist confidence to accept cat/dog
TOP_K = 5
SPECIALIZED_MODEL_PATH = "models/cat_dog_mobilenetv2.h5"
TEST_IMAGE_DEFAULT = "data/test/image.jpg"

# small list of substrings that strongly indicate cat/dog in ImageNet labels
CAT_KEYWORDS = ("cat", "kitten")
DOG_KEYWORDS = ("dog", "puppy", "hound", "terrier", "retriever", "shepherd", "wolfhound", "spaniel", "beagle", "poodle")

def load_img_array(p):
    img = image.load_img(p, target_size=(IMG_SIZE, IMG_SIZE))
    return image.img_to_array(img)

def show_text_result(img_arr, title, info_lines):
    plt.figure(figsize=(6,4))
    plt.imshow(img_arr.astype("uint8"))
    plt.axis("off")
    plt.title(title)
    plt.gcf().text(0.01, 0.01, "\n".join(info_lines), fontsize=9)
    plt.show()

def pipeline(img_path):
    arr = load_img_array(img_path)

    # General model
    print("Loading ImageNet general model...")
    gen = GeneralMobileNetV2(weights="imagenet", include_top=True, input_shape=(IMG_SIZE,IMG_SIZE,3))
    xg = np.expand_dims(arr.copy(), axis=0)
    xg = general_preprocess(xg)
    preds = gen.predict(xg)
    top = general_decode_preds(preds, top=TOP_K)[0]
    top_lines = [f"{i+1}. {t[1]} ({t[2]:.3f})" for i,t in enumerate(top)]
    print("General top:", top_lines)

    # check if any top-k label indicates cat/dog (keyword match)
    gen_found = False
    gen_label = None
    gen_conf = 0.0
    for _, desc, prob in top:
        d = desc.lower()
        if any(k in d for k in CAT_KEYWORDS):
            gen_found=True; gen_label="cat"; gen_conf=float(prob); break
        if any(k in d for k in DOG_KEYWORDS):
            gen_found=True; gen_label="dog"; gen_conf=float(prob); break

    # Specialized model (if exists)
    spec_exists = os.path.exists(SPECIALIZED_MODEL_PATH)
    spec_label=None; spec_conf=0.0; spec_raw=None
    if spec_exists:
        spec = load_model(SPECIALIZED_MODEL_PATH)
        xs = np.expand_dims(arr.copy(), axis=0)
        xs = spec_preprocess(xs)
        raw = float(spec.predict(xs)[0][0])
        spec_raw = raw
        spec_label = "dog" if raw >= 0.5 else "cat"
        spec_conf = raw if raw>=0.5 else 1-raw
        print(f"Specialized raw={raw:.4f} -> {spec_label} conf={spec_conf:.4f}")

    # Decision logic:
    # 1) If specialized is confident -> accept
    if spec_exists and spec_conf >= SPEC_CONF_THRESH:
        print("SPECIALIZED confident -> accepting specialized label")
        info = [f"Specialized: {spec_label} (conf={spec_conf:.3f})"] + [""] + top_lines
        show_text_result(arr, f"Result: {spec_label}", info)
        return

    # 2) Else if general strongly says cat/dog -> accept (if specialized exists prefer specialized output)
    if gen_found and gen_conf >= GENERAL_CONF_THRESH:
        print("GENERAL strongly suggests cat/dog -> accepting general (and showing specialized if present)")
        chosen_label = spec_label if (spec_exists and spec_conf>0) else gen_label
        info = [f"General: {gen_label} (conf={gen_conf:.3f})"]
        if spec_exists:
            info.append(f"Specialized (raw): {spec_raw:.4f} -> {spec_label} (conf={spec_conf:.3f})")
        info += [""] + top_lines
        show_text_result(arr, f"Result: {chosen_label}", info)
        return

    # 3) Otherwise -> Unknown / Not cat/dog
    print("NEITHER model confident -> returning UNKNOWN (not cat or dog)")
    info = ["Result: UNKNOWN / not cat or dog", "Reason: low confidence from both models", "General top predictions:"] + top_lines
    show_text_result(arr, "UNKNOWN", info)
    return

if __name__ == "__main__":
    img = sys.argv[1] if len(sys.argv)==2 else TEST_IMAGE_DEFAULT
    if not os.path.exists(img):
        print("Image not found:", img); sys.exit(1)
    pipeline(img)
