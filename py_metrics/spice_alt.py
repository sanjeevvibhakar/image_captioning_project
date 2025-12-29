import numpy as np
import nltk

# Ensure required NLTK resources are available
for pkg in ["punkt", "punkt_tab", "averaged_perceptron_tagger", "wordnet", "omw-1.4"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}")
    except LookupError:
        nltk.download(pkg)

class Spice:
    """
    Lightweight SPICE-like semantic F1 metric using token overlap.
    Approximates SPICE behavior without Java dependency.
    """
    def __init__(self):
        pass

    def compute_score(self, gts, res):
        img_ids = list(gts.keys())
        scores = []

        for i in img_ids:
            references = gts[i]          # list of reference strings
            hypothesis = res[i][0]       # single generated caption string

            # Tokenize all reference captions and hypothesis
            ref_tokens = set()
            for ref in references:
                ref_tokens.update(nltk.word_tokenize(ref.lower()))
            hyp_tokens = set(nltk.word_tokenize(hypothesis.lower()))

            # Compute F1 overlap
            intersection = len(ref_tokens & hyp_tokens)
            precision = intersection / len(hyp_tokens) if len(hyp_tokens) > 0 else 0
            recall = intersection / len(ref_tokens) if len(ref_tokens) > 0 else 0
            f1 = 0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)
            scores.append(f1)

        return float(np.mean(scores)), scores

    def method(self):
        return "SPICE"
