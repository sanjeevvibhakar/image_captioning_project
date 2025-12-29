import nltk
import numpy as np
from nltk.translate.meteor_score import single_meteor_score

# Ensure required resources
for pkg in ["punkt", "punkt_tab", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg)

class Meteor:
    """Pure Python METEOR scorer using NLTK"""
    def compute_score(self, gts, res):
        img_ids = list(gts.keys())
        scores = []

        for i in img_ids:
            hypothesis = res[i][0]  # predicted caption
            references = gts[i]     # list of ground truth captions

            # Tokenize hypothesis and references
            hyp_tokens = nltk.word_tokenize(hypothesis.lower())
            ref_scores = []
            for ref in references:
                ref_tokens = nltk.word_tokenize(ref.lower())
                score = single_meteor_score(ref_tokens, hyp_tokens)
                ref_scores.append(score)

            scores.append(np.mean(ref_scores))

        return float(np.mean(scores)), scores

    def method(self):
        return "METEOR"
