import torch
from torchvision import transforms
from PIL import Image
from baseline_model import CaptionNet
from transformers import AutoTokenizer
import os

# ==== CONFIG ====
checkpoint_path = "caption_model_epoch10.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==== MODEL & TOKENIZER ====
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size

embed_size = 256
hidden_size = 512
num_layers = 1

# Initialize model
model = CaptionNet(embed_size, hidden_size, vocab_size, num_layers).to(device)
model.eval()

# Load checkpoint
if os.path.exists(checkpoint_path):
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"✅ Loaded checkpoint from {checkpoint_path}")
else:
    print("❌ Checkpoint not found. Please train the model first.")
    exit()

# ==== IMAGE PREPROCESS ====
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406),
                         (0.229, 0.224, 0.225))
])

def generate_caption(image_path, max_length=30):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).to(device)

    # Ensure batch dimension
    if image_tensor.dim() == 3:
        image_tensor = image_tensor.unsqueeze(0)

    with torch.no_grad():
        features = model.encoder(image_tensor)
    if features.dim() == 1:
        features = features.unsqueeze(0)

    # ---- Greedy decoding ----
    sampled_ids = []
    inputs = torch.tensor([tokenizer.cls_token_id], dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(max_length):
        outputs = model.decoder(features, inputs)
        next_token_id = outputs[:, -1, :].argmax(dim=-1).item()
        sampled_ids.append(next_token_id)

        if next_token_id == tokenizer.sep_token_id:
            break

        # Append the new token to inputs
        inputs = torch.cat([inputs, torch.tensor([[next_token_id]], device=device)], dim=1)

    # Convert token IDs to words
    tokens = tokenizer.convert_ids_to_tokens(sampled_ids)
    caption = []
    for token in tokens:
        if token in ["[CLS]", "[PAD]", "[SEP]"]:
            continue
        caption.append(token)

    return " ".join(caption)

    # ---- Greedy decoding ----
    sampled_ids = []
    inputs = torch.tensor([tokenizer.cls_token_id], dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(max_length):
        outputs = model.decoder(features, inputs)
        next_token_id = outputs[:, -1, :].argmax(dim=-1).item()
        sampled_ids.append(next_token_id)
        if next_token_id == tokenizer.sep_token_id:
            break
        inputs = torch.cat([inputs, torch.tensor([[next_token_id]], device=device)], dim=1)

    # Convert token IDs to words
    tokens = tokenizer.convert_ids_to_tokens(sampled_ids)
    caption = []
    for token in tokens:
        if token in ["[CLS]", "[PAD]", "[SEP]"]:
            continue
        caption.append(token)
    caption = " ".join(caption)


    # Convert token IDs to words
    tokens = tokenizer.convert_ids_to_tokens(sampled_ids[0].cpu().numpy())
    caption = []
    for token in tokens:
        if token == tokenizer.sep_token or token == "[SEP]":
            break
        if token not in ["[CLS]", "[PAD]"]:
            caption.append(token)
    return " ".join(caption)

# ==== TEST ====
if __name__ == "__main__":
    image_path = "C:\\Users\\Sanjeev Vibhakar\\Desktop\\image_captioning_project\\data\\test2017\\000000000001.jpg"  # 🔹 Replace with your image filename
    if not os.path.exists(image_path):
        print("❌ 000000001309.jpg not found — please place an image in the project folder.")
    else:
        caption = generate_caption(image_path)
        print("\n🖼️ Generated Caption:")
        print(f"➡️ {caption}")
 