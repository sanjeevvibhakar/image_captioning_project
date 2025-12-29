import json
import torch
from PIL import Image
import matplotlib.pyplot as plt
from torchvision import transforms
from transformers import AutoTokenizer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import os

from baseline_model import CaptionNet  # Your trained model

# ========= CONFIG =========
annotation_file = "./data/annotations/captions_val2017.json"
image_folder = "./data/val2017"
checkpoint_path = "caption_model_epoch10.pth"
vocab_name = "bert-base-uncased"

# ========= LOAD MODEL =========
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
tokenizer = AutoTokenizer.from_pretrained(vocab_name)
vocab_size = tokenizer.vocab_size

model = CaptionNet(embed_size=256, hidden_size=512, vocab_size=vocab_size, num_layers=1)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)
model.eval()

print(f"✅ Loaded checkpoint from {checkpoint_path}")

# ========= LOAD ANNOTATIONS =========
with open(annotation_file, "r") as f:
    annotations = json.load(f)

# Pick an image with captions
example = annotations["annotations"][4610]  # choose index
image_id = example["image_id"]

image_info = next(img for img in annotations["images"] if img["id"] == image_id)
image_filename = image_info["file_name"]
image_path = os.path.join(image_folder, image_filename)

# All reference captions
ref_captions = [ann["caption"] for ann in annotations["annotations"] if ann["image_id"] == image_id]

# ========= IMAGE PREPROCESSING =========
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ========= GENERATE CAPTION =========
def generate_caption(image_path, max_length=30):
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.encoder(image_tensor)
        input_ids = [tokenizer.cls_token_id]

        for _ in range(max_length):
            caption_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
            outputs = model.decoder(features, caption_tensor)
            next_token_id = outputs[:, -1, :].argmax(dim=-1).item()
            input_ids.append(next_token_id)

            if next_token_id == tokenizer.sep_token_id:
                break

        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        caption = tokenizer.convert_tokens_to_string(tokens)
    return caption

generated_caption = generate_caption(image_path)

# ========= AUTOMATIC ANALYSIS =========
def auto_analysis(gt_captions, pred):
    gt_text = " ".join(gt_captions).lower()
    pred_l = pred.lower()

    analysis = []

    # object match
    for obj in ["dog", "cat", "bus", "car", "person", "bike", "ball"]:
        if obj in gt_text and obj in pred_l:
            analysis.append(f"• Correct object identification: '{obj}'")
        elif obj in gt_text and obj not in pred_l:
            analysis.append(f"• Missed object: '{obj}'")

    # action match
    for verb in ["running", "jumping", "playing", "eating", "sitting", "driving", "standing"]:
        if verb in gt_text and verb in pred_l:
            analysis.append(f"• Captured correct action: '{verb}'")

    # generic phrasing
    if "group of" in pred_l:
        analysis.append("• Uses generic phrasing such as 'group of'")

    if len(analysis) == 0:
        analysis.append("• General alignment but lacks fine-grained details")

    return analysis

analysis_output = auto_analysis(ref_captions, generated_caption)

# ========= BLEU SCORE =========
references = [tokenizer.tokenize(c) for c in ref_captions]
candidate = tokenizer.tokenize(generated_caption)
smooth_fn = SmoothingFunction().method1
bleu = sentence_bleu(references, candidate, smoothing_function=smooth_fn)

# ========= DISPLAY =========
print(f"\n🖼️ Image: {image_filename}")
print("📜 Ground Truth Captions:")
for i, cap in enumerate(ref_captions):
    print(f"  {i+1}. {cap}")

print("\n🤖 Model Generated Caption:")
print(f"  ➡️ {generated_caption}")

print("\n🧠 Analysis:")
for a in analysis_output:
    print(" ", a)

print(f"\n🎯 BLEU Score: {bleu:.4f}")

if os.path.exists(image_path):
    img = Image.open(image_path)
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Predicted: {generated_caption[:80]}...")
    plt.show()
else:
    print("⚠️ Image not found:", image_path)
