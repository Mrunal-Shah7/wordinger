# model.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCRNN(nn.Module):
    """
    A very small CRNN for word-level handwriting recognition.
    Input: (B, 1, H=32, W=128)
    Output: log-probabilities (T, B, num_classes) suitable for nn.CTCLoss
    """
    def __init__(self, num_classes, img_h=32):
        super().__init__()
        assert img_h == 32, "This simple model expects height=32"
        # CNN backbone (reduce height to 1-ish, keep width temporal)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),  # (B,64,32,128)
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2,2)),                          # (B,64,16,64)

            nn.Conv2d(64, 128, kernel_size=3, padding=1), # (B,128,16,64)
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2,2)),                          # (B,128,8,32)

            nn.Conv2d(128, 256, kernel_size=3, padding=1),# (B,256,8,32)
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2,1)),                          # (B,256,4,32) keep width

            nn.Conv2d(256, 512, kernel_size=3, padding=1),# (B,512,4,32)
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
            nn.MaxPool2d((2,1)),                          # (B,512,2,32)

            nn.Conv2d(512, 512, kernel_size=2),           # (B,512,1,31) kernel=2 reduces height to 1
            nn.ReLU(inplace=True)
        )

        # Recurrent part
        self.rnn_hidden = 256
        self.rnn = nn.LSTM(input_size=512, hidden_size=self.rnn_hidden,
                           num_layers=2, bidirectional=True, batch_first=False)

        # Final classifier
        self.fc = nn.Linear(self.rnn_hidden * 2, num_classes)

    def forward(self, x):
        # x: (B,1,32,128)
        conv = self.cnn(x)                # (B,512,1,W')
        b, c, h, w = conv.size()
        conv = conv.squeeze(2)           # (B,512,W')
        conv = conv.permute(2, 0, 1)     # (W', B, 512) -> sequence length = W'
        rnn_out, _ = self.rnn(conv)      # (W', B, 2*hidden)
        logits = self.fc(rnn_out)        # (W', B, num_classes)
        log_probs = F.log_softmax(logits, dim=2)
        return log_probs                 # shape (T, B, C)
