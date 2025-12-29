import os
import torch
from baseline_model import CaptionNet
from data_loader import CocoCaptionDataset, transform
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from tqdm import tqdm

def main():
    # ===== Hyperparameters =====
    embed_size = 256
    hidden_size = 512
    num_layers = 1
    batch_size = 32
    num_epochs = 10   # <-- increase total target epochs to 5
    learning_rate = 0.001

    # ===== Paths =====
    train_img_dir = './data/train2017'
    train_annotation_file = './data/annotations/captions_train2017.json'
    checkpoint_path = "caption_model_epoch5.pth"
  # resume from your last checkpoint

    # ===== Tokenizer =====
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    vocab_size = tokenizer.vocab_size

    # ===== Dataset & DataLoader =====
    train_dataset = CocoCaptionDataset(
        train_img_dir,
        train_annotation_file,
        tokenizer_name='bert-base-uncased',
        max_length=30,
        transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

    # ===== Model, Loss, Optimizer =====
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CaptionNet(embed_size, hidden_size, vocab_size, num_layers).to(device)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # ===== Load checkpoint (resume) =====
    start_epoch = 0
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"✅ Loaded checkpoint from {checkpoint_path}")
        try:
            start_epoch = int(''.join(filter(str.isdigit, checkpoint_path)))
        except ValueError:
            start_epoch = 2
        print(f"🔁 Resuming from epoch {start_epoch}")

    # ===== Training Loop =====
    model.train()
    for epoch in range(start_epoch, num_epochs):
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")

        for images, input_ids, attention_mask in progress_bar:
            images = images.to(device)
            captions = input_ids.to(device)

            # Forward pass
            outputs = model(images, captions[:, :-1])  # teacher forcing
            outputs = outputs[:, 1:, :]
            targets = captions[:, 1:]

            # Compute loss
            outputs = outputs.reshape(-1, vocab_size)
            targets = targets.reshape(-1)
            loss = criterion(outputs, targets)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)
        print(f"✅ Epoch {epoch+1}/{num_epochs} complete — Avg Loss: {avg_loss:.4f}")

        # ===== Save checkpoint =====
        ckpt_name = f"caption_model_epoch{epoch+1}.pth"
        torch.save(model.state_dict(), ckpt_name)
        print(f"💾 Saved checkpoint: {ckpt_name}\n")

    print("🎉 Training Complete!")

if __name__ == "__main__":
    main()
