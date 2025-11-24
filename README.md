# CRNN Handwritten Word Recognition

A PyTorch implementation of a CRNN (Convolutional Recurrent Neural Network) for handwritten word recognition, designed for the IAM Handwriting Database.

## Project Structure

```
handwritten-crnn/
│
├── data/
│   ├── raw/              # Original dataset files
│   ├── processed/        # Preprocessed data
│   ├── train/            # Training split
│   ├── val/              # Validation split
│   └── test/             # Test split
│
├── src/
│   ├── model.py          # CRNN architecture (VGG + BiLSTM + CTC)
│   ├── dataset.py        # IAM dataset loader & transforms
│   ├── train.py          # Training loop
│   ├── test.py           # Inference & evaluation
│   ├── utils.py          # Decoders & metrics (CER/WER)
│   └── config.py         # Hyperparameters & paths
│
├── notebooks/
│   └── exploratory.ipynb # Data exploration
│
├── outputs/
│   ├── checkpoints/      # Saved models
│   ├── logs/             # Training logs
│   └── samples/          # Inference samples
```

## Installation

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Dataset Preparation

1. Download the IAM Handwriting Database (words.tgz and xmls).
2. Extract images to `data/raw/words`.
3. Place split files (train.txt, val.txt, test.txt) in `data/train`, `data/val`, `data/test` respectively.
   - Format: `path/to/image.png label_text`

## Usage

### Training

To train the model:

```bash
python -m src.train
```

Adjust hyperparameters in `src/config.py` if needed.

### Testing

To evaluate on the test set:

```bash
python -m src.test
```

## Model Architecture

- **Feature Extractor**: VGG-style CNN (7 layers)
- **Sequence Modeling**: Bidirectional LSTM (2 layers, 256 hidden units)
- **Decoder**: Connectionist Temporal Classification (CTC) with Greedy Decoding

## Metrics

- **CER**: Character Error Rate
- **WER**: Word Error Rate
