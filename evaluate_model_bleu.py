import os
import random
import json
from tqdm import tqdm
import torch
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer
from baseline_model import CaptionNet

# ---------- CONFIG ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
checkpoint_path = "caption_model_epoch10.pth"
annotation_file = "./data/annotations/captions_val2017.json"
image_dir = "./data/val2017"
num_samples = 100   # Number of random images to evaluate
max_length = 30
# ----------------------------

# ✅ Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size

model = CaptionNet(embed_size=256, hidden_size=512, vocab_size=vocab_size, num_layers=1).to(device)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()
print(f"✅ Loaded model from {checkpoint_path}")

# ✅ Transform for input image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

# ✅ Load COCO annotations
with open(annotation_file, "r") as f:
    data = json.load(f)
annotations = data["annotations"]
images = data["images"]

# Create image_id → captions mapping
captions_dict = {}
for ann in annotations:
    img_id = ann["image_id"]
    if img_id not in captions_dict:
        captions_dict[img_id] = []
    captions_dict[img_id].append(ann["caption"])

# Create image_id → file_name mapping
file_dict = {img["id"]: img["file_name"] for img in images}

# ---------- CAPTION GENERATION ----------
def generate_caption(model, image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        # Encode image features (float, ok)
        features = model.encoder(image_tensor)  # [1, embed_size]

        # Start token ([CLS])
        inputs = torch.tensor([[tokenizer.cls_token_id]], dtype=torch.long).to(device)
        caption_tokens = []

        for _ in range(max_length):
            # Pass integer token IDs to decoder
            outputs = model.decoder(features, inputs)  # decoder expects integer IDs
            predicted = outputs[:, -1, :].argmax(dim=-1)  # [batch_size]
            token_id = predicted.item()

            if token_id == tokenizer.sep_token_id:
                break

            caption_tokens.append(token_id)

            # Append the new token ID (long) for next step
            inputs = torch.cat([inputs, predicted.unsqueeze(0)], dim=1).long()

        caption = tokenizer.decode(caption_tokens, skip_special_tokens=True)
    return caption

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.encoder(image_tensor)
        inputs = torch.tensor([[tokenizer.cls_token_id]], dtype=torch.long).to(device)
        caption_tokens = []

        for _ in range(max_length):
            outputs = model.decoder(inputs, features)  # Decoder forward
            predicted = outputs[:, -1, :].argmax(1)    # [batch, vocab]
            token = predicted.item()

            if token == tokenizer.sep_token_id:
                break

            caption_tokens.append(token)
            # Append new token as integer
            inputs = torch.cat([inputs, predicted.unsqueeze(0)], dim=1)

        caption = tokenizer.decode(caption_tokens, skip_special_tokens=True)
    return caption
# ----------------------------------------

# ✅ Evaluate random subset
sampled_ids = random.sample(list(captions_dict.keys()), num_samples)
total_bleu = 0
smooth = SmoothingFunction().method1

print(f"\n🔍 Evaluating {num_samples} random samples...\n")

for img_id in tqdm(sampled_ids):
    img_path = os.path.join(image_dir, file_dict[img_id])
    if not os.path.exists(img_path):
        continue

    generated_caption = generate_caption(model, img_path)
    reference_captions = captions_dict[img_id]

    score = sentence_bleu(
        [ref.split() for ref in reference_captions],
        generated_caption.split(),
        smoothing_function=smooth
    )
    total_bleu += score

avg_bleu = total_bleu / len(sampled_ids)
print(f"\n🎯 Average BLEU Score on {num_samples} COCO samples: {avg_bleu:.4f}")
