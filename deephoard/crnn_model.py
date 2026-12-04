"""CRNN of achimrabus/polyscriptor inference_pylaia_native.py (MIT, Copyright (c) 2025-2026 Achim Rabus, commit 7bec26e6; see NOTICE), copied without
its torchvision/inference wrapper so achimrabus/crnn-ctc-russian can be loaded with plain torch."""
import torch
import torch.nn as nn


class CRNN(nn.Module):
    def __init__(self, img_height=128, num_channels=1, num_classes=100, cnn_filters=(12, 24, 48, 48),
                 cnn_poolsize=(2, 2, 0, 2), rnn_hidden=256, rnn_layers=3, dropout=0.5):
        super().__init__()
        layers, inc = [], num_channels
        for i, outc in enumerate(cnn_filters):
            layers += [nn.Conv2d(inc, outc, kernel_size=3, padding=1, dilation=1), nn.BatchNorm2d(outc), nn.LeakyReLU(0.2, inplace=True)]
            if cnn_poolsize[i] > 0:
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            inc = outc
        self.cnn = nn.Sequential(*layers)
        pools = sum(1 for p in cnn_poolsize if p > 0)
        self.rnn = nn.LSTM(input_size=cnn_filters[-1] * (img_height // 2 ** pools), hidden_size=rnn_hidden,
                           num_layers=rnn_layers, dropout=dropout if rnn_layers > 1 else 0, bidirectional=True, batch_first=False)
        self.lin_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x):
        conv = self.cnn(x)
        b, c, h, w = conv.size()
        conv = conv.permute(3, 0, 1, 2).reshape(w, b, c * h)
        out, _ = self.rnn(conv)
        return torch.nn.functional.log_softmax(self.fc(self.lin_dropout(out)), dim=2)
