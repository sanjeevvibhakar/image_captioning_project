import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from models.attention_model import AttentionCaptionNet

# ================= CONFIG =================
IMAGE_PATH = "./data/val2017/000000002157.jpg"
CHECKPOINT = "./checkpoints_attention/attention_epoch3.pth"
VOCAB = "bert-base-uncased"
MAX_LEN = 30

# ================= SETUP =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(VOCAB)

model = AttentionCaptionNet(vocab_size=tokenizer.vocab_size)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model = model.to(device)
model.eval()

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ================= INFERENCE =================
def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        features = model.encoder(image)
        input_ids = [tokenizer.cls_token_id]

        for _ in range(MAX_LEN):
            tokens = torch.tensor(input_ids).unsqueeze(0).to(device)

            # ✅ FIX: decoder returns ONLY outputs
            outputs = model.decoder(features, tokens)

            next_token = outputs[:, -1, :].argmax(dim=-1).item()

            # 🔒 repetition guard
            if len(input_ids) > 2 and next_token == input_ids[-1]:
                break

            input_ids.append(next_token)

            if next_token == tokenizer.sep_token_id:
                break

    caption = tokenizer.decode(input_ids, skip_special_tokens=True)
    return caption

# ================= RUN =================
caption = generate_caption(IMAGE_PATH)
print("\n🖼 Image:", IMAGE_PATH)
print("🤖 Attention Caption:", caption)
