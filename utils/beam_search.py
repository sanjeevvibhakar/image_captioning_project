import torch
import torch.nn.functional as F


def beam_search_caption(
    model,
    image,
    tokenizer,
    device,
    beam_size=5,
    max_len=30
):
    model.eval()

    with torch.no_grad():
        image = image.unsqueeze(0).to(device)

        # Start token
        start_token = tokenizer.cls_token_id
        end_token = tokenizer.sep_token_id

        sequences = [[start_token]]
        scores = torch.zeros(1).to(device)

        for _ in range(max_len):
            all_candidates = []

            for i, seq in enumerate(sequences):
                input_ids = torch.tensor(seq).unsqueeze(0).to(device)

                outputs = model(image, input_ids)
                logits = outputs[:, -1, :]
                probs = F.log_softmax(logits, dim=-1)

                topk_probs, topk_ids = probs.topk(beam_size)

                for k in range(beam_size):
                    candidate = seq + [topk_ids[0][k].item()]
                    candidate_score = scores[i] + topk_probs[0][k]
                    all_candidates.append((candidate, candidate_score))

            ordered = sorted(all_candidates, key=lambda x: x[1], reverse=True)
            sequences = [x[0] for x in ordered[:beam_size]]
            scores = torch.stack([x[1] for x in ordered[:beam_size]])

            if all(seq[-1] == end_token for seq in sequences):
                break

        decoded = [
            tokenizer.decode(seq, skip_special_tokens=True)
            for seq in sequences
        ]

        return decoded
