import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from models.transformer_model import TransformerCaptionModel

# ================= CONFIG =================
IMAGE_PATH = r"C:\Users\Sanjeev Vibhakar\Desktop\image_captioning_project\data\val2017\000000001000.jpg"

CHECKPOINT = "./checkpoints_transformer/transformer_epoch1.pth"
VOCAB = "bert-base-uncased"
MAX_LEN = 30

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(VOCAB)

model = TransformerCaptionModel(vocab_size=tokenizer.vocab_size)
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def generate_caption(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        input_ids = [tokenizer.cls_token_id]

        for _ in range(MAX_LEN):
            tokens = torch.tensor(input_ids).unsqueeze(0).to(device)
            outputs = model(image, tokens)
            next_token = outputs[:, -1].argmax(dim=-1).item()

            input_ids.append(next_token)
            if next_token == tokenizer.sep_token_id:
                break

    return tokenizer.decode(input_ids, skip_special_tokens=True)


print("Caption:", generate_caption(IMAGE_PATH))
