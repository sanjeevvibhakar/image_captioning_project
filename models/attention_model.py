import torch
import torch.nn as nn
import torchvision.models as models
from models.attention import Attention


# =========================
# Encoder (ResNet50)
# =========================
class EncoderCNN(nn.Module):
    def __init__(self, encoded_image_size=14):
        super().__init__()

        resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # 🔒 Freeze all layers
        for param in resnet.parameters():
            param.requires_grad = False

        # 🔓 Unfreeze ONLY last block (layer4)
        for param in resnet.layer4.parameters():
            param.requires_grad = True

        # Remove avgpool & fc
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)

        self.adaptive_pool = nn.AdaptiveAvgPool2d(
            (encoded_image_size, encoded_image_size)
        )

    def forward(self, images):
        features = self.resnet(images)               # (B, 2048, H, W)
        features = self.adaptive_pool(features)      # (B, 2048, 14, 14)
        features = features.permute(0, 2, 3, 1)      # (B, 14, 14, 2048)
        features = features.view(
            features.size(0), -1, 2048
        )                                            # (B, 196, 2048)
        return features


# =========================
# Decoder with Attention
# =========================
class AttentionDecoder(nn.Module):
    def __init__(self, attention_dim, embed_dim, decoder_dim, vocab_size):
        super().__init__()

        self.attention = Attention(2048, decoder_dim, attention_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTMCell(embed_dim + 2048, decoder_dim)
        self.fc = nn.Linear(decoder_dim, vocab_size)

        self.init_h = nn.Linear(2048, decoder_dim)
        self.init_c = nn.Linear(2048, decoder_dim)

    def init_hidden_state(self, encoder_out):
        mean_encoder = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder)
        c = self.init_c(mean_encoder)
        return h, c

    def forward(self, encoder_out, captions):
        batch_size = encoder_out.size(0)
        embeddings = self.embedding(captions)

        h, c = self.init_hidden_state(encoder_out)
        outputs = []

        for t in range(embeddings.size(1)):
            context, _ = self.attention(encoder_out, h)
            lstm_input = torch.cat([embeddings[:, t], context], dim=1)
            h, c = self.lstm(lstm_input, (h, c))
            out = self.fc(h)
            outputs.append(out)

        outputs = torch.stack(outputs, dim=1)
        return outputs


# =========================
# Full Attention Model
# =========================
class AttentionCaptionNet(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=256,
        attention_dim=256,
        decoder_dim=512
    ):
        super().__init__()

        self.encoder = EncoderCNN()
        self.decoder = AttentionDecoder(
            attention_dim=attention_dim,
            embed_dim=embed_dim,
            decoder_dim=decoder_dim,
            vocab_size=vocab_size
        )

    def forward(self, images, captions):
        encoder_out = self.encoder(images)
        outputs = self.decoder(encoder_out, captions)
        return outputs
