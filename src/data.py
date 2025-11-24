# data.py
import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

class WordDataset(Dataset):
    """
    Expects:
      - image_folder/
          img1.png
          img2.png
      - labels.txt with lines:  <filename> <transcription>
    All images are resized to (32,128) and converted to grayscale.
    """
    def __init__(self, image_folder, labels_path, charset, img_size=(32,128), transform=None):
        self.image_folder = image_folder
        self.img_h, self.img_w = img_size
        self.transform = transform
        self.charset = charset
        self.char2idx = {c:i for i,c in enumerate(self.charset)}
        self.samples = []
        with open(labels_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2: continue
                filename, text = parts
                path = os.path.join(image_folder, filename)
                if os.path.exists(path):
                    self.samples.append((path, text))
        if transform is None:
            self.transform = T.Compose([
                T.Grayscale(num_output_channels=1),
                T.Resize((self.img_h, self.img_w)),
                T.ToTensor(),  # -> [0,1], shape (1,H,W)
            ])

    def __len__(self):
        return len(self.samples)

    def text_to_labels(self, text):
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def __getitem__(self, idx):
        while True:  # keep retrying until a valid sample is returned
            path, text = self.samples[idx]

            try:
                img = Image.open(path).convert('L')
            except Exception as e:
                print(f"[WARNING] Skipping corrupted image: {path}")
                # choose another random index
                idx = random.randint(0, len(self.samples) - 1)
                continue

            img = self.transform(img)
            labels = torch.tensor(self.text_to_labels(text), dtype=torch.long)
            return img, labels, text


def collate_fn(batch):
    """
    Very simple collate: stack images (assumed fixed size), concat labels for CTC
    Returns:
      images: (B,1,H,W)
      targets: 1D tensor of concatenated labels
      target_lengths: tensor of each label length
      texts: list of original strings
    """
    imgs = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    texts = [item[2] for item in batch]
    images = torch.stack(imgs, dim=0)
    target_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
    if len(labels) > 0:
        targets = torch.cat(labels).to(torch.long)
    else:
        targets = torch.tensor([], dtype=torch.long)
    return images, targets, target_lengths, texts
