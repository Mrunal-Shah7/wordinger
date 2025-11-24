# utils.py
import json
import editdistance  # provided by python-Levenshtein as 'editdistance' or fallback

def save_charset(charset, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(charset, f, ensure_ascii=False, indent=2)

def load_charset(path):
    import json
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def greedy_ctc_decode(log_probs, idx2char, blank_idx=None):
    """
    log_probs: Tensor (T, C) or (T, B, C) - if batch supplied, handle single sample/batch outside
    For simplicity we provide single-sample decode helper below which expects (T, C).
    """
    import torch
    if log_probs.dim() == 3:
        # handle batch size 1
        log_probs = log_probs[:,0,:]
    probs = log_probs.exp()
    _, max_inds = torch.max(probs, dim=1)  # (T,)
    max_inds = max_inds.cpu().numpy().tolist()
    # collapse repeats and remove blanks
    blank = blank_idx if blank_idx is not None else len(idx2char)  # fallback
    prev = None
    out = []
    for idx in max_inds:
        if idx == prev:
            prev = idx
            continue
        if idx != blank:
            out.append(idx2char[idx])
        prev = idx
    return ''.join(out)

def cer(pred, truth):
    # character error rate (edit distance / length)
    if len(truth) == 0:
        return 0.0 if len(pred)==0 else 1.0
    ed = editdistance.eval(pred, truth)
    return ed / len(truth)

def wer(pred, truth):
    pred = pred.strip()
    truth = truth.strip()

    # If both empty:
    if not truth and not pred:
        return 0.0

    # If truth empty but prediction not empty:
    if not truth and pred:
        return 1.0

    # Tokenize into word lists (each sample has 1 word)
    pred_words = pred.split()
    truth_words = truth.split()

    # Compute Levenshtein distance on words
    m = len(pred_words)
    n = len(truth_words)

    # DP matrix
    dp = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if pred_words[i - 1] == truth_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution
            )

    return dp[m][n] / max(1, n)


