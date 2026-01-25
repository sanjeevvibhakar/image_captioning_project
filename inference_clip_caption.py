import torch
from PIL import Image
from transformers import AutoTokenizer
from torchvision import transforms

from models.transformer_model import TransformerCaptionModel
from utils.beam_search import beam_search_caption
from utils.clip_reranker import CLIPReranker


# ---------------- CONFIG ----------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = "/content/drive/MyDrive/image_captioning_project/checkpoints_transformer/transformer_epoch4.pth"
IMAGE_PATH = "sample.jpg"

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ---------------- LOAD TOKENIZER ----------------
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size

# ---------------- LOAD MODEL ----------------
model = TransformerCaptionModel(vocab_size=vocab_size).to(DEVICE)
model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
model.eval()

# ---------------- LOAD IMAGE ----------------
pil_image = Image.open(IMAGE_PATH).convert("RGB")
image_tensor = transform(pil_image).to(DEVICE)

# ---------------- BEAM SEARCH ----------------
captions = beam_search_caption(
    model=model,
    image=image_tensor,
    tokenizer=tokenizer,
    device=DEVICE,
    beam_size=5,
    max_len=30
)

print("\n🔹 Beam captions:")
for i, c in enumerate(captions):
    print(f"{i+1}. {c}")

# ---------------- CLIP RERANK ----------------
reranker = CLIPReranker(DEVICE)

best_caption, scores = reranker.rerank(
    pil_image,
    captions
)

print("\n🔥 CLIP similarity scores:")
for c, s in zip(captions, scores):
    print(f"{s:.3f} | {c}")

print("\n✅ FINAL SELECTED CAPTION:")
print(best_caption)
