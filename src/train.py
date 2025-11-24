# train.py
import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model_resnet_crnn import ResNetCRNN
from data import WordDataset, collate_fn
from utils import save_charset

TRAIN_IMAGES = "../data/train_images"
TRAIN_LABELS = "../data/train_labels.txt"

VAL_IMAGES = "../data/val_images"
VAL_LABELS = "../data/val_labels.txt"

CHECKPOINT_DIR = "../checkpoints"

EPOCHS = 20
BATCH_SIZE = 16           # 32 may be too big for ResNet+512 width
LR = 1e-3

DEFAULT_CHARSET = "abcdefghijklmnopqrstuvwxyz0123456789"


def build_charset(extra=""):
    return list(DEFAULT_CHARSET + extra)


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    charset = build_charset()
    num_classes = len(charset) + 1  # +1 for CTC blank

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    save_charset(charset, os.path.join(CHECKPOINT_DIR, "charset.json"))

    # IMPORTANT: use width 512
    train_ds = WordDataset(TRAIN_IMAGES, TRAIN_LABELS, charset, img_size=(32, 512))
    val_ds   = WordDataset(VAL_IMAGES, VAL_LABELS, charset, img_size=(32, 512))

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn
    )

    print("Training samples:", len(train_ds))
    print("Validation samples:", len(val_ds))

    model = ResNetCRNN(num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    ctc_loss = nn.CTCLoss(blank=len(charset), zero_infinity=True)

    best_val = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for images, targets, target_lengths, _ in pbar:

            images = images.to(device)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            # Forward pass
            log_probs = model(images)         # B, T, C
            B, T, C = log_probs.shape

            # reshape for CTC -> (T, B, C)
            log_probs = log_probs.permute(1, 0, 2)

            # Input lengths are all T
            input_lengths = torch.full(
                size=(B,), fill_value=T, dtype=torch.long, device=device
            )

            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=running_loss / (pbar.n + 1))

        # VALIDATION
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets, target_lengths, _ in val_loader:

                images = images.to(device)
                targets = targets.to(device)
                target_lengths = target_lengths.to(device)

                log_probs = model(images)
                B, T, C = log_probs.shape
                log_probs = log_probs.permute(1, 0, 2)

                input_lengths = torch.full(
                    size=(B,), fill_value=T, dtype=torch.long, device=device
                )

                loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        print(f"VAL LOSS: {val_loss:.4f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict()},
                os.path.join(CHECKPOINT_DIR, "best.pth"))
            print("Saved best model")


if __name__ == "__main__":
    train()
