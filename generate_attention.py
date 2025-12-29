import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from models.attention_model import AttentionCaptionNet

# ================= CONFIG =================
image_path = "./data/val2017/000000205282.jpg"
checkpoint_path = "./checkpoints_attention/attention_epoch10.pth"
max_len = 30

# ================= SETUP =================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size

model = AttentionCaptionNet(vocab_size=vocab_size)
model.load_state_dict(torch.load(checkpoint_path, map_location=device))
model = model.to(device)
model.eval()

print("✅ Attention Model Loaded")

# ================= TRANSFORM =================
transform = transforms.Compose([
    transforms.Resize((256,256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ================= GENERATE =================
def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        encoder_out = model.encoder(image_tensor)
        h, c = model.decoder.init_hidden_state(encoder_out)

        caption = [tokenizer.cls_token_id]

        for _ in range(max_len):
            caption_tensor = torch.tensor([caption]).to(device)
            embeddings = model.decoder.embedding(caption_tensor[:, -1])

            context, _ = model.decoder.attention(encoder_out, h)
            lstm_input = torch.cat([embeddings.squeeze(1), context], dim=1)

            h, c = model.decoder.lstm(lstm_input, (h, c))
            preds = model.decoder.fc(h)

            next_word = preds.argmax(dim=1).item()
            caption.append(next_word)

            if next_word == tokenizer.sep_token_id:
                break

    return tokenizer.decode(caption, skip_special_tokens=True)

# ================= RUN =================
caption = generate_caption(image_path)
print("\n🖼 Image:", image_path)
print("📝 Caption:", caption)
