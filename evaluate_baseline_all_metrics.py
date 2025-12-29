import os, json, random, torch, matplotlib.pyplot as plt
from tqdm import tqdm
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer
from baseline_model import CaptionNet

# Metrics
from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider
from py_metrics.meteor_alt import Meteor

try:
    from py_metrics.spice_alt import Spice  # Python fallback (no Java)
except ImportError:
    from pycocoevalcap.spice.spice import Spice


# ========= CONFIG =========
val_img_dir = "./data/val2017"
val_anno_file = "./data/annotations/captions_val2017.json"
checkpoint_path = "caption_model_epoch10.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========= LOAD MODEL =========
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size
model = CaptionNet(256, 512, vocab_size, 1).to(device)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model.eval()
print(f"✅ Loaded model from {checkpoint_path}")

# ========= TRANSFORMS =========
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ========= GENERATE CAPTION =========
def generate_caption(image_path, max_len=30):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = model.encoder(image_tensor)
        input_ids = [tokenizer.cls_token_id]
        for _ in range(max_len):
            cap_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
            outputs = model.decoder(features, cap_tensor)
            next_token = outputs[:, -1, :].argmax(dim=-1).item()
            input_ids.append(next_token)
            if next_token == tokenizer.sep_token_id:
                break
        caption = tokenizer.decode(input_ids, skip_special_tokens=True)
        return caption.replace(" ##", "").strip()

# ========= LOAD ANNOTATIONS =========
with open(val_anno_file, "r") as f:
    data = json.load(f)
annotations = data["annotations"]
images = {img["id"]: img["file_name"] for img in data["images"]}

# ========= SAMPLE & GENERATE =========
sample_ids = random.sample(list(images.keys()), 100)
gts, res = {}, {}
print("🔍 Generating captions for 100 random images...")

for i, img_id in enumerate(tqdm(sample_ids)):
    img_path = os.path.join(val_img_dir, images[img_id])
    if not os.path.exists(img_path):
        continue
    ref_caps = [a["caption"] for a in annotations if a["image_id"] == img_id]
    pred_cap = generate_caption(img_path)
    gts[str(i)] = ref_caps
    res[str(i)] = [pred_cap]

# ========= EVALUATE AVAILABLE METRICS =========
print("\n⚙️ Evaluating metrics...")
scorers = [
    (Bleu(4), ["BLEU1", "BLEU2", "BLEU3", "BLEU4"]),
    (Meteor(), "METEOR"),
    (Rouge(), "ROUGE_L"),
    (Cider(), "CIDEr"),
    (Spice(), "SPICE")
]


final_scores = {}
for scorer, method in scorers:
    score, _ = scorer.compute_score(gts, res)
    if isinstance(method, list):
        for m, s in zip(method, score):
            final_scores[m] = round(s, 4)
    else:
        final_scores[method] = round(score, 4)

# ========= DISPLAY RESULTS =========
print("\n📊 Baseline Model Evaluation Results:")
for k, v in final_scores.items():
    print(f"{k:10s}: {v}")

# ========= SAVE & PLOT =========
with open("baseline_metrics.json", "w") as f:
    json.dump(final_scores, f, indent=2)
print("\n💾 Saved metrics → baseline_metrics.json")

# Plot bar chart
plt.figure(figsize=(8, 5))
plt.bar(final_scores.keys(), final_scores.values())
plt.title("Baseline Model Evaluation Metrics (CNN + LSTM)")
plt.ylabel("Score")
plt.xlabel("Metric")
plt.grid(axis="y", linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("baseline_metrics.png")
print("📈 Saved plot → baseline_metrics.png")
plt.show()
