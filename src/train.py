# train.py (no argparse version)
import os
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import SimpleCRNN
from data import WordDataset, collate_fn
from utils import save_charset

# -------------------------------------------------------
# HARDCODE YOUR PATHS AND PARAMETERS HERE
# -------------------------------------------------------

TRAIN_IMAGES = "../data/train_images"
TRAIN_LABELS = "../data/train_labels.txt"

VAL_IMAGES = "../data/val_images"
VAL_LABELS = "../data/val_labels.txt"

CHECKPOINT_DIR = "../checkpoints"

EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

# characters to learn
DEFAULT_CHARSET = "abcdefghijklmnopqrstuvwxyz0123456789"

# -------------------------------------------------------
# TRAINING LOGIC BELOW
# -------------------------------------------------------

def build_charset(additional=''):
    cs = list(DEFAULT_CHARSET + additional)
    return cs

def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    charset = build_charset()
    num_classes = len(charset) + 1  # CTC blank class
    
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    save_charset(charset, os.path.join(CHECKPOINT_DIR, "charset.json"))

    # Create datasets
    train_ds = WordDataset(TRAIN_IMAGES, TRAIN_LABELS, charset, img_size=(32,128))
    val_ds = WordDataset(VAL_IMAGES, VAL_LABELS, charset, img_size=(32,128))

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    print(f"Training samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")

    # Model, optimizer, loss
    model = SimpleCRNN(num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    ctc_loss = nn.CTCLoss(blank=len(charset), zero_infinity=True)

    best_val_loss = float("inf")

    # Training loop
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        
        for images, targets, target_lengths, _ in pbar:
            images = images.to(device)
            targets = targets.to(device)

            log_probs = model(images)
            Tt, B, C = log_probs.size()
            input_lengths = torch.full((B,), Tt, dtype=torch.long).to(device)

            loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=running_loss / (pbar.n + 1))

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets, target_lengths, _ in val_loader:
                images = images.to(device)
                targets = targets.to(device)

                log_probs = model(images)
                Tt, B, C = log_probs.size()
                input_lengths = torch.full((B,), Tt, dtype=torch.long).to(device)

                loss = ctc_loss(log_probs, targets, input_lengths, target_lengths)
                val_loss += loss.item()

        val_loss /= max(1, len(val_loader))
        print(f"Validation loss: {val_loss:.4f}")

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(CHECKPOINT_DIR, "best.pth")
            torch.save({"epoch": epoch, "model_state": model.state_dict()}, ckpt_path)
            print(f"Saved best model to {ckpt_path}")

if __name__ == "__main__":
    train()
