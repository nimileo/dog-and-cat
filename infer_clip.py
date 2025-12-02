# infer_clip.py
import os, sys, torch, numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import clip  

TEST_IMAGE_DEFAULT = "data/test/image.jpg"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

prompts = ["a photo of a cat", "a photo of a dog", "a photo of something that is not a cat or dog"]

def show(img_path, title, lines):
    im = Image.open(img_path).convert("RGB")
    plt.figure(figsize=(6,4)); plt.imshow(im); plt.axis("off")
    plt.title(title); plt.gcf().text(0.01,0.01,"\n".join(lines), fontsize=9); plt.show()

def pipeline(img_path):
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    image = preprocess(Image.open(img_path).convert("RGB")).unsqueeze(0).to(DEVICE)
    text = clip.tokenize(prompts).to(DEVICE)

    with torch.no_grad():
        image_features = model.encode_image(image)
        text_features  = model.encode_text(text)

        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features  /= text_features.norm(dim=-1, keepdim=True)

        sims = (image_features @ text_features.T).squeeze(0).cpu().numpy()  # cosine similarities
    # format and decide
    for i,p in enumerate(prompts):
        print(f"{i+1}. {p} -> sim={sims[i]:.4f}")

    best_idx = int(np.argmax(sims))
    best = prompts[best_idx]
    conf = float(sims[best_idx])

    lines = [f"{i+1}. {prompts[i]} (sim={sims[i]:.4f})" for i in range(len(prompts))]
    if best_idx == 2:  # "not a cat or dog"
        show(img_path, "Result: UNKNOWN (not cat/dog)", lines)
    else:
        # optionally also run specialized model for final cat/dog decision
        show(img_path, f"Result (CLIP): {best.split()[-1]} (sim={conf:.3f})", lines)

if __name__ == "__main__":
    img = sys.argv[1] if len(sys.argv)==2 else TEST_IMAGE_DEFAULT
    if not os.path.exists(img):
        print("Image not found:", img); sys.exit(1)
    pipeline(img)
