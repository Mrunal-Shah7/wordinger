# test.py (automatic version - no argparse)
import os
import json
import torch
from torch.utils.data import DataLoader

from data import WordDataset, collate_fn
#from model import SimpleCRNN
from model_resnet_crnn import ResNetCRNN
from utils import greedy_ctc_decode, cer, wer

# -------------------------------------------------------
# HARDCODE PATHS HERE
# -------------------------------------------------------

TEST_IMAGES = "../data/test_images"
TEST_LABELS = "../data/test_labels.txt"

CHECKPOINT_DIR = "../checkpoints"

# -------------------------------------------------------
# TEST LOGIC BELOW
# -------------------------------------------------------

def test():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load charset
    charset_path = os.path.join(CHECKPOINT_DIR, "charset.json")
    with open(charset_path, "r", encoding="utf-8") as f:
        charset = json.load(f)

    idx2char = {i: c for i, c in enumerate(charset)}
    blank_idx = len(charset)
    num_classes = len(charset) + 1

    # Load dataset
    test_ds = WordDataset(TEST_IMAGES, TEST_LABELS, charset, img_size=(32,128))
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=collate_fn)

    print(f"Test samples: {len(test_ds)}")

    # Load model
    #model = SimpleCRNN(num_classes=num_classes).to(device)
    model = ResNetCRNN(num_classes=num_classes).to(device)
    ckpt_path = os.path.join(CHECKPOINT_DIR, "best.pth")

    if not os.path.exists(ckpt_path):
        print(f"ERROR: Model checkpoint not found at {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    total_cer = 0.0
    total_wer = 0.0
    count = 0

    results = []

    with torch.no_grad():
        for images, targets, target_lengths, texts in test_loader:
            images = images.to(device)

            # Forward pass
            log_probs = model(images)

            # Decode output
            pred_text = greedy_ctc_decode(log_probs, idx2char, blank_idx=blank_idx)
            true_text = texts[0]

            # Compute error
            sample_cer = cer(pred_text, true_text)
            sample_wer = wer(pred_text, true_text)

            total_cer += sample_cer
            total_wer += sample_wer
            count += 1

            results.append((true_text, pred_text, sample_cer, sample_wer))

    # Calculate averages
    avg_cer = total_cer / max(1, count)
    avg_wer = total_wer / max(1, count)

    print("\n===== TEST RESULTS =====")
    print(f"Total samples: {count}")
    print(f"Average CER: {avg_cer:.4f}")
    print(f"Average WER: {avg_wer:.4f}")

    # Save outputs to file
    results_path = os.path.join(CHECKPOINT_DIR, "test_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        for truth, pred, c, w in results:
            f.write(f"GT: {truth}\tPRED: {pred}\tCER: {c:.3f}\tWER: {w}\n")

    print(f"\nDetailed results saved to: {results_path}")


if __name__ == "__main__":
    test()
