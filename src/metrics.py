# metrics.py
# (Optional helper if you want to run CER/WER externally)
from utils import cer, wer

def evaluate_pairs(pairs):
    """
    pairs: iterable of (truth, pred)
    returns avg_cer, avg_wer
    """
    tot_cer = 0.0
    tot_wer = 0.0
    n = 0
    for truth, pred in pairs:
        tot_cer += cer(pred, truth)
        tot_wer += wer(pred, truth)
        n += 1
    if n == 0: return 0.0, 0.0
    return tot_cer / n, tot_wer / n
