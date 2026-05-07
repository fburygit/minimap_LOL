import torch
import torch.nn as nn


class SmallIconCNN(nn.Module):
    def __init__(self, input_size=48, dropout_rate=0.3):
        super().__init__()

        # =========================
        # ENCODEUR CONVOLUTIF
        # =========================
        self.encoder = nn.Sequential(
            # Bloc 1 : 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 2 : 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 3 : 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            # Bloc 4 : 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # =========================
        # CALCUL DYNAMIQUE DU FLATTEN
        # =========================
        with torch.no_grad():
            dummy = torch.zeros(1, 3, input_size, input_size)
            encoded = self.encoder(dummy)
            flatten_size = encoded.view(1, -1).shape[1]

        # =========================
        # TÊTE DE CLASSIFICATION
        # =========================
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flatten_size, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":
    model = SmallIconCNN(input_size=48)

    x = torch.randn(1, 3, 48, 48)
    y = model(x)

    print("Input shape :", x.shape)
    print("Output shape :", y.shape)
    print("Output value :", y.item())

    assert y.shape == (1, 1)
    assert 0 <= y.item() <= 1

    print("Test OK.")