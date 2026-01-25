import os
import json
import torch
from tqdm import tqdm
from PIL import Image
from transformers import AutoTokenizer
from torchvision import transforms

from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.rouge.rouge import Rouge
from pycocoevalcap.cider.cider import Cider

from models.transformer_model import TransformerCaptionModel
from utils.beam_search import beam_search_caption
from utils.clip_reranker import CLIPReranker


# ================= CONFIG =================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_DIR = "/content/data/coco/images/val2017"
ANNOTATION_FILE = "/content/data/coco/annotations/captions_val2017.json"

CHECKPOINT = "/content/drive/MyDrive/image_captioning_project/checkpoints_transformer/transformer_epoch4.pth"

NUM_SAMPLES = 1000     # 🔥 1000 is enough for paper
BEAM_SIZE = 5


# ================= IMAGE TRANSFORM =================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ================= LOAD ANNOTATIONS =================

with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

img_id_to_file = {
    img["id"]: img["file_name"]
    for img in coco["images"]
}

gt_captions = {}

for ann in coco["annotations"]:
    img_id = ann["image_id"]
    gt_captions.setdefault(img_id, [])
    gt_captions[img_id].append(ann["caption"])


image_ids = list(gt_captions.keys())[:NUM_SAMPLES]


# ================= LOAD MODEL =================

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size

model = TransformerCaptionModel(vocab_size=vocab_size).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

clip_reranker = CLIPReranker(DEVICE)


# ================= STORAGE =================

references = {}
hypotheses = {}


# ================= EVALUATION LOOP =================

print("🔍 Running evaluation...")

for img_id in tqdm(image_ids):

    img_file = img_id_to_file[img_id]
    img_path = os.path.join(IMAGE_DIR, img_file)

    pil_image = Image.open(img_path).convert("RGB")
    image_tensor = transform(pil_image).to(DEVICE)

    # -------- Beam search --------
    captions = beam_search_caption(
        model=model,
        image=image_tensor,
        tokenizer=tokenizer,
        device=DEVICE,
        beam_size=BEAM_SIZE
    )

    # -------- CLIP reranking --------
    best_caption, _ = clip_reranker.rerank(
        pil_image,
        captions
    )

    hypotheses[img_id] = [best_caption]
    references[img_id] = gt_captions[img_id]


# ================= METRICS =================

print("\n📊 Computing metrics...")

bleu = Bleu(4)
meteor = Meteor()
rouge = Rouge()
cider = Cider()

bleu_score, _ = bleu.compute_score(references, hypotheses)
meteor_score, _ = meteor.compute_score(references, hypotheses)
rouge_score, _ = rouge.compute_score(references, hypotheses)
cider_score, _ = cider.compute_score(references, hypotheses)


# ================= RESULTS =================

print("\n================ RESULTS ================\n")

print(f"BLEU-1 : {bleu_score[0]:.4f}")
print(f"BLEU-2 : {bleu_score[1]:.4f}")
print(f"BLEU-3 : {bleu_score[2]:.4f}")
print(f"BLEU-4 : {bleu_score[3]:.4f}")
print(f"METEOR : {meteor_score:.4f}")
print(f"ROUGE-L: {rouge_score:.4f}")
print(f"CIDEr  : {cider_score:.4f}")

print("\n========================================\n")
