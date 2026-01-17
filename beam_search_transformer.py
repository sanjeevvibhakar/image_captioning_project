import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoTokenizer

from models.transformer_model import TransformerCaptionModel

# ================= CONFIG =================
IMAGE_PATH = r"C:\Users\Sanjeev Vibhakar\Desktop\image_captioning_project\data\val2017\000000001000.jpg"
CHECKPOINT = "./checkpoints_transformer/transformer_epoch1.pth"
VOCAB = "bert-base-uncased"
BEAM_SIZE = 5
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


def beam_search(image):
    image = Image.open(image).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    sequences = [([tokenizer.cls_token_id], 0.0)]

    with torch.no_grad():
        for _ in range(MAX_LEN):
            all_candidates = []

            for seq, score in sequences:
                if seq[-1] == tokenizer.sep_token_id:
                    all_candidates.append((seq, score))
                    continue

                tokens = torch.tensor(seq).unsqueeze(0).to(device)
                outputs = model(image, tokens)
                log_probs = torch.log_softmax(outputs[:, -1], dim=-1)

                topk = torch.topk(log_probs, BEAM_SIZE)

                for i in range(BEAM_SIZE):
                    candidate = (
                        seq + [topk.indices[0][i].item()],
                        score + topk.values[0][i].item(),
                    )
                    all_candidates.append(candidate)

            sequences = sorted(all_candidates, key=lambda x: x[1], reverse=True)[
                :BEAM_SIZE
            ]

    return tokenizer.decode(sequences[0][0], skip_special_tokens=True)


print("Beam Caption:", beam_search(IMAGE_PATH))
