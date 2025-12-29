import json
import torch
import random
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from baseline_model import CaptionNet

# ================================
# CONFIG
# ================================
ANNOTATION_FILE = "./data/annotations/captions_val2017.json"
IMAGE_FOLDER = "./data/val2017"
CHECKPOINT = "caption_model_epoch10.pth"
VOCAB = "bert-base-uncased"

NUM_EXAMPLES = 8  # generate 8 examples for report

# ================================
# LOAD MODEL
# ================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(VOCAB)
vocab_size = tokenizer.vocab_size

model = CaptionNet(embed_size=256, hidden_size=512, vocab_size=vocab_size, num_layers=1)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model = model.to(device)
model.eval()

print("✅ Model Loaded")

# ================================
# TRANSFORM
# ================================
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ================================
# LOAD COCO ANNOTATIONS
# ================================
with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

ann = coco["annotations"]
images = coco["images"]

# map: image_id → list of captions
gt_map = {}
for a in ann:
    gt_map.setdefault(a["image_id"], []).append(a["caption"])

print("📘 Loaded annotation index")

# ================================
# CAPTION GENERATOR
# ================================
def generate_caption(image_path, max_len=30):
    img = Image.open(image_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.encoder(img_t)
        input_ids = [tokenizer.cls_token_id]

        for _ in range(max_len):
            caption_t = torch.tensor(input_ids).unsqueeze(0).to(device)
            out = model.decoder(features, caption_t)
            next_word = out[0, -1].argmax().item()
            input_ids.append(next_word)
            if next_word == tokenizer.sep_token_id:
                break

    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    caption = tokenizer.convert_tokens_to_string(tokens)
    return caption.replace("[CLS]", "").replace("[SEP]", "").strip()

# ================================
# SIMPLE HEURISTIC ANALYZER
# ================================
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

# ================================
# GENERATE REPORT OUTPUTS
# ================================
print("\n==================== QUALITATIVE SAMPLES ====================\n")

selected = random.sample(list(gt_map.keys()), NUM_EXAMPLES)

for i, img_id in enumerate(selected):
    img_info = next(x for x in images if x["id"] == img_id)
    file = img_info["file_name"]
    path = f"{IMAGE_FOLDER}/{file}"

    gt_captions = gt_map[img_id]
    pred = generate_caption(path)
    analysis = auto_analysis(gt_captions, pred)

    print(f"\nExample {i+1}: {file}")
    print("Ground Truth Captions:")
    for cap in gt_captions[:3]:
        print(f" • {cap}")

    print("\nModel Prediction:")
    print(" •", pred)

    print("\nAnalysis:")
    for a in analysis:
        print(a)

    print("\n-------------------------------------------------------------")
