# data.py
import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class WordDataset(Dataset):
    """
    Loads words + labels.
    Images are resized to (32, 320).
    """
    def __init__(self, image_folder, labels_path, charset, img_size=(32,512), transform=None):
        self.image_folder = image_folder
        self.img_h, self.img_w = img_size
        self.charset = charset
        self.char2idx = {c:i for i,c in enumerate(self.charset)}

        self.samples = []
        with open(labels_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line: continue
                name, text = line.split(maxsplit=1)
                path = os.path.join(image_folder, name)
                if os.path.exists(path):
                    self.samples.append((path, text))

        # Default transforms
        if transform is None:
            self.transform = T.Compose([
                T.Grayscale(num_output_channels=1),
                T.Resize((self.img_h, self.img_w)),
                T.ToTensor(),
            ])
        else:
            self.transform = transform

    def __len__(self):
        return len(self.samples)

    def text_to_labels(self, text):
        return [self.char2idx[c] for c in text if c in self.char2idx]

    def __getitem__(self, idx):
        path, text = self.samples[idx]

        # Load image robustly
        try:
            img = Image.open(path).convert("L")
        except:
            # skip corrupted images
            new_idx = random.randint(0, len(self.samples) - 1)
            return self.__getitem__(new_idx)

        img = self.transform(img)
        labels = torch.tensor(self.text_to_labels(text), dtype=torch.long)

        return img, labels, text


def collate_fn(batch):
    """
    Returns:
      images: B×1×32×320
      targets: concatenated labels
      target_lengths: (B,)
      texts: list of ground-truth strings
    """
    images = []
    targets = []
    target_lengths = []
    texts = []

    for img, label, text in batch:
        images.append(img)
        targets.append(label)
        target_lengths.append(len(label))
        texts.append(text)

    images = torch.stack(images, 0)
    targets = torch.cat(targets, 0)
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)

    return images, targets, target_lengths, texts
