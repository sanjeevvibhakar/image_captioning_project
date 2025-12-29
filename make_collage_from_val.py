
import os
import json
import random
import textwrap
from PIL import Image, ImageDraw, ImageFont

# ------------- USER CONFIG -------------
ANNOTATION_FILE = "./data/annotations/captions_val2017.json"
IMAGE_FOLDER = "./data/val2017"
CHECKPOINT = "caption_model_epoch10.pth"
VOCAB = "bert-base-uncased"

COLS = 4
ROWS = 3
NUM_EXAMPLES = COLS * ROWS

IMG_W = 380
IMG_H = 260
PADDING = 20
GT_LINES = 0           # set to 0 to hide GT captions, >0 to show that many GT captions below image
CAPTION_OVERLAY_H = 56 # height of predicted-caption overlay at top of each image

OUTPUT_FILE = "dataset_collage_minimal.png"
CPU_ONLY = False       # set True if you want to force CPU inference
# ---------------------------------------

# --- model imports ---
import torch
from torchvision import transforms
from transformers import AutoTokenizer
from baseline_model import CaptionNet

device = torch.device("cpu" if CPU_ONLY else ("cuda" if torch.cuda.is_available() else "cpu"))

# --- load tokenizer & model ---
tokenizer = AutoTokenizer.from_pretrained(VOCAB)
vocab_size = tokenizer.vocab_size

model = CaptionNet(embed_size=256, hidden_size=512, vocab_size=vocab_size, num_layers=1)
if not os.path.exists(CHECKPOINT):
    raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.to(device)
model.eval()

# --- transforms ---
transform = transforms.Compose([
    transforms.Resize((IMG_H, IMG_W)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# --- load annotations ---
with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

annotations = coco["annotations"]
images_meta = coco["images"]
gt_map = {}
for a in annotations:
    gt_map.setdefault(a["image_id"], []).append(a["caption"])
id_to_file = {img["id"]: img["file_name"] for img in images_meta}

available = [i for i in gt_map.keys() if id_to_file.get(i) and os.path.exists(os.path.join(IMAGE_FOLDER, id_to_file[i]))]
if len(available) < NUM_EXAMPLES:
    raise RuntimeError(f"Need {NUM_EXAMPLES} images; found {len(available)} available.")

selected = random.sample(available, NUM_EXAMPLES)

# --- caption generation ---
def generate_caption(image_path, max_len=30):
    img = Image.open(image_path).convert("RGB")
    im_t = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model.encoder(im_t)
        input_ids = [tokenizer.cls_token_id]
        for _ in range(max_len):
            cap_t = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0).to(device)
            out = model.decoder(feats, cap_t)
            nxt = out[0, -1, :].argmax().item()
            input_ids.append(nxt)
            if nxt == tokenizer.sep_token_id:
                break
    return tokenizer.decode(input_ids, skip_special_tokens=True).strip()

# --- canvas sizes & fonts ---
cell_w = IMG_W
cell_h = IMG_H + (20 if GT_LINES > 0 else 0)
canvas_w = COLS * cell_w + (COLS + 1) * PADDING
canvas_h = ROWS * (IMG_H + (60 if GT_LINES > 0 else 0)) + (ROWS + 1) * PADDING

canvas = Image.new("RGB", (canvas_w, canvas_h), (255,255,255))
draw = ImageDraw.Draw(canvas)

# fonts (fallback to default)
try:
    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    gt_font = ImageFont.truetype("DejaVuSans.ttf", 14)
except Exception:
    title_font = ImageFont.load_default()
    gt_font = ImageFont.load_default()

x = PADDING
y = PADDING

for idx, img_id in enumerate(selected):
    fname = id_to_file[img_id]
    path = os.path.join(IMAGE_FOLDER, fname)
    try:
        im = Image.open(path).convert("RGB").resize((IMG_W, IMG_H))
    except Exception:
        im = Image.new("RGB", (IMG_W, IMG_H), (230,230,230))
        ImageDraw.Draw(im).text((10, IMG_H//2), "Image missing", fill=(0,0,0), font=gt_font)

    # generate caption
    pred = generate_caption(path)
    pred_wrapped = textwrap.fill(pred, width=45)

    # paste image
    canvas.paste(im, (x, y))

    # overlay for predicted caption (semi-transparent white)
    overlay = Image.new("RGBA", (IMG_W, CAPTION_OVERLAY_H), (255,255,255,220))
    canvas.paste(overlay, (x, y), overlay)
    draw.multiline_text((x+10, y+8), pred_wrapped, font=title_font, fill=(10,10,10))

    # optional ground-truth lines below image
    if GT_LINES > 0:
        gt_caps = gt_map.get(img_id, [])[:GT_LINES]
        gt_block = "\n".join(["- " + textwrap.fill(g, width=60) for g in gt_caps])
        gt_y = y + IMG_H + 6
        draw.multiline_text((x+6, gt_y), gt_block, font=gt_font, fill=(80,80,80), spacing=4)

    # advance
    x += cell_w + PADDING
    if (idx + 1) % COLS == 0:
        x = PADDING
        y += IMG_H + (60 if GT_LINES > 0 else 0) + PADDING

# save
canvas.save(OUTPUT_FILE, dpi=(150,150))
print("Saved minimal collage to:", OUTPUT_FILE)
