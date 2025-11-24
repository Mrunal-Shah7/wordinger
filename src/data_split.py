import os
import glob
import shutil
import random

# ================================
# MODIFY THIS PATH ONLY
# ================================
DATASET_ROOT = r"C:/Users/shahm/Downloads/iam_words"   # <-- fix your path here

WORDS_DIR = os.path.join(DATASET_ROOT, "words")
LABELS_FILE = os.path.join(DATASET_ROOT, "words.txt")

OUT_DIR = "../data"   # outputs to your project root data/

TRAIN_DIR = os.path.join(OUT_DIR, "train_images")
VAL_DIR   = os.path.join(OUT_DIR, "val_images")
TEST_DIR  = os.path.join(OUT_DIR, "test_images")

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

train_labels = open(os.path.join(OUT_DIR, "train_labels.txt"), "w", encoding="utf-8")
val_labels   = open(os.path.join(OUT_DIR, "val_labels.txt"), "w", encoding="utf-8")
test_labels  = open(os.path.join(OUT_DIR, "test_labels.txt"), "w", encoding="utf-8")

# 1. Load all actual image paths (recursive)
print("Scanning .png files recursively...")
all_images = glob.glob(os.path.join(WORDS_DIR, "**", "*.png"), recursive=True)

# Convert list to dict: { "a02-008-00-00": full/path/to/file.png }
image_map = {}
for path in all_images:
    filename = os.path.basename(path)
    key = filename.replace(".png", "")  # "a02-008-00-00"
    image_map[key] = path

print(f"Found {len(image_map)} images.")

# 2. Read the labels (CORRECT PARSE)
samples = []
print("Reading labels...")

with open(LABELS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        # Correct IAM format:
        # wordID  status  x  y  w  h  tag  transcription
        fields = line.split()

        img_id = fields[0]          # a02-008-00-00
        transcription = fields[-1]  # ONLY the last field is the actual word

        # only if image exists
        if img_id in image_map:
            samples.append((img_id, transcription))

print(f"Matched {len(samples)} labelled images.")

# 3. Shuffle and split
random.shuffle(samples)
n = len(samples)

train_split = int(0.8 * n)
val_split   = int(0.9 * n)

train_samples = samples[:train_split]
val_samples   = samples[train_split:val_split]
test_samples  = samples[val_split:]

def copy_samples(sample_list, out_dir, label_file):
    for img_id, text in sample_list:
        src = image_map[img_id]
        dst = os.path.join(out_dir, img_id + ".png")
        shutil.copy(src, dst)
        label_file.write(f"{img_id}.png {text}\n")

copy_samples(train_samples, TRAIN_DIR, train_labels)
copy_samples(val_samples, VAL_DIR, val_labels)
copy_samples(test_samples, TEST_DIR, test_labels)

train_labels.close()
val_labels.close()
test_labels.close()

print("DONE! Dataset prepared successfully.")
