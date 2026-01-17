import os
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm
from torch.cuda.amp import autocast, GradScaler

from data_loader import CocoCaptionDataset, transform
from models.attention_model import AttentionCaptionNet


def main():
    # ================= CONFIG =================
    train_img_dir = "./data/train2017"
    train_ann = "./data/annotations/captions_train2017.json"

    batch_size = 24
    num_epochs = 10
    checkpoint_dir = "./checkpoints_attention"
    os.makedirs(checkpoint_dir, exist_ok=True)

    num_workers = 4
    pin_memory = True

    # ================= SETUP =================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    vocab_size = tokenizer.vocab_size

    # ================= DATA =================
    train_dataset = CocoCaptionDataset(
        train_img_dir,
        train_ann,
        tokenizer_name="bert-base-uncased",
        max_length=30,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    # ================= MODEL =================
    model = AttentionCaptionNet(vocab_size=vocab_size).to(device)

    criterion = torch.nn.CrossEntropyLoss(
        ignore_index=tokenizer.pad_token_id
    )

    # ================= OPTIMIZER (ENCODER + DECODER LRs) =================
    encoder_params = []
    decoder_params = []

    for name, param in model.named_parameters():
        if param.requires_grad:
            if "encoder" in name:
                encoder_params.append(param)
            else:
                decoder_params.append(param)

    optimizer = torch.optim.Adam([
        {"params": encoder_params, "lr": 1e-5},   # CNN (layer4)
        {"params": decoder_params, "lr": 1e-4},   # Decoder + Attention
    ])

    scaler = GradScaler()

    # ================= RESUME =================
    start_epoch = 0
    checkpoints = sorted(
        [f for f in os.listdir(checkpoint_dir) if f.endswith(".pth")]
    )

    if checkpoints:
        latest_ckpt = checkpoints[-1]
        model.load_state_dict(
            torch.load(os.path.join(checkpoint_dir, latest_ckpt), map_location=device)
        )
        start_epoch = int(latest_ckpt.split("epoch")[1].split(".")[0])
        print(f"🔁 Resuming from epoch {start_epoch}")

    # ================= PARAM CHECK =================
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"🧠 Trainable params: {trainable:,} / {total:,}")

    print("🚀 Attention Model Training Started")

    # ================= TRAIN LOOP =================
    for epoch in range(start_epoch, num_epochs):
        model.train()
        total_loss = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{num_epochs}"
        )

        for images, captions, _ in progress:
            images = images.to(device, non_blocking=True)
            captions = captions.to(device, non_blocking=True)

            optimizer.zero_grad()

            with autocast():
                outputs = model(images, captions[:, :-1])
                outputs = outputs.reshape(-1, vocab_size)
                targets = captions[:, 1:].reshape(-1)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            progress.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"✅ Epoch {epoch+1} | Avg Loss: {avg_loss:.4f}")

        ckpt_path = f"{checkpoint_dir}/attention_epoch{epoch+1}.pth"
        torch.save(model.state_dict(), ckpt_path)
        print(f"💾 Saved: {ckpt_path}\n")

    print("🎉 Attention Model Training Complete!")


if __name__ == "__main__":
    main()
