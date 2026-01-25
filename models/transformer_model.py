import torch
import torch.nn as nn
import torchvision.models as models
import math


# =========================
# Positional Encoding
# =========================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]
        

# =========================
# CNN Encoder (ResNet50)
# =========================
class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        for p in resnet.parameters():
            p.requires_grad = False
        for p in resnet.layer4.parameters():
            p.requires_grad = True

        modules = list(resnet.children())[:-2]
        self.cnn = nn.Sequential(*modules)

    def forward(self, images):
        features = self.cnn(images)                   # (B, 2048, H, W)
        features = features.flatten(2)                # (B, 2048, HW)
        features = features.permute(0, 2, 1)          # (B, HW, 2048)
        return features


# =========================
# Transformer Decoder
# =========================
class TransformerCaptionModel(nn.Module):
    def __init__(
        self,
        vocab_size,
        d_model=512,
        nhead=8,
        num_layers=2,
        dim_feedforward=2048,
        dropout=0.1,
        max_len=50,
    ):
        super().__init__()

        self.encoder = CNNEncoder()
        self.encoder_proj = nn.Linear(2048, d_model)

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.positional_encoding = PositionalEncoding(d_model, max_len)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, images, captions):
        # Encode image
        enc_out = self.encoder(images)
        enc_out = self.encoder_proj(enc_out)

        # Embed captions
        tgt = self.embedding(captions)
        tgt = self.positional_encoding(tgt)

        # Causal mask
        tgt_len = tgt.size(1)
        mask = torch.triu(
            torch.ones(tgt_len, tgt_len, device=tgt.device), diagonal=1
        ).bool()

        out = self.decoder(
            tgt=tgt,
            memory=enc_out,
            tgt_mask=mask
        )

        logits = self.fc(out)
        return logits
