# models/attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class Attention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, encoder_out, decoder_hidden):
        """
        encoder_out: (batch_size, num_pixels, encoder_dim)
        decoder_hidden: (batch_size, decoder_dim)
        """
        att1 = self.encoder_att(encoder_out)                      # (B, P, A)
        att2 = self.decoder_att(decoder_hidden).unsqueeze(1)      # (B, 1, A)
        att = torch.tanh(att1 + att2)
        e = self.full_att(att).squeeze(2)                          # (B, P)
        alpha = F.softmax(e, dim=1)
        context = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)   # (B, encoder_dim)
        return context, alpha
