import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
import json

from data_loader import CocoCaptionDataset, transform
from models.transformer_model import TransformerCaptionModel
from pycocotools.coco import COCO
from pycocoevalcap.eval import COCOEvalCap


def main():
    # ================= CONFIG =================
    val_img_dir = "/content/drive/MyDrive/coco/val2017"
    val_ann = "/content/drive/MyDrive/coco/annotations/captions_val2017.json"
    CHECKPOINT = "/content/drive/MyDrive/checkpoints_transformer/transformer_epoch10.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    dataset = CocoCaptionDataset(
        val_img_dir,
        val_ann,
        tokenizer_name="bert-base-uncased",
        max_length=30,
        transform=transform
    )

    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    model = TransformerCaptionModel(vocab_size=tokenizer.vocab_size)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model = model.to(device)
    model.eval()

    results = []

    with torch.no_grad():
        for img, _, img_id in tqdm(loader):
            img = img.to(device)

            seq = [tokenizer.cls_token_id]
            for _ in range(30):
                tokens = torch.tensor(seq).unsqueeze(0).to(device)
                out = model(img, tokens)
                next_token = out[:, -1].argmax(dim=-1).item()
                seq.append(next_token)
                if next_token == tokenizer.sep_token_id:
                    break

            caption = tokenizer.decode(seq, skip_special_tokens=True)
            results.append({
                "image_id": int(img_id.item()),
                "caption": caption
            })

    with open("transformer_results.json", "w") as f:
        json.dump(results, f)

    coco = COCO(val_ann)
    cocoRes = coco.loadRes("transformer_results.json")
    cocoEval = COCOEvalCap(coco, cocoRes)
    cocoEval.evaluate()

    for metric, score in cocoEval.eval.items():
        print(f"{metric}: {score:.4f}")


if __name__ == "__main__":
    main()
