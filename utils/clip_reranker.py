import torch
import clip
import torch.nn.functional as F
from PIL import Image


class CLIPReranker:
    def __init__(self, device="cuda"):
        self.device = device

        self.model, self.preprocess = clip.load(
            "ViT-B/32",
            device=self.device
        )

        self.model.eval()

    @torch.no_grad()
    def score(self, image, captions):
        """
        image: PIL Image
        captions: list[str]
        """

        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        text_tokens = clip.tokenize(captions).to(self.device)

        image_features = self.model.encode_image(image_input)
        text_features = self.model.encode_text(text_tokens)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

        similarity = (image_features @ text_features.T).squeeze(0)

        return similarity.cpu().tolist()

    def rerank(self, image, captions):
        scores = self.score(image, captions)
        best_idx = scores.index(max(scores))
        return captions[best_idx], scores
