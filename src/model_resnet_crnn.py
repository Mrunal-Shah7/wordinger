# model_resnet_crnn.py
import torch
import torch.nn as nn
import torchvision.models as models

class ResNetCRNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # Load ResNet18 backbone (no pretrained weights)
        resnet = models.resnet18(weights=None)

        # Modify first conv to accept 1-channel grayscale images
        resnet.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

        # Use all layers except the final FC head
        self.cnn = nn.Sequential(*list(resnet.children())[:-2])

        # BiLSTM head
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            bidirectional=True
        )

        # Final classification layer (for CTC output)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        # x: B×1×32×320
        conv = self.cnn(x)              # → B×512×H'×W'
        conv = conv.squeeze(2)          # → B×512×W'
        conv = conv.permute(0, 2, 1)    # → B×T×512

        rnn_out, _ = self.rnn(conv)     # → B×T×512

        out = self.fc(rnn_out)          # → B×T×C
        return out.log_softmax(2)
