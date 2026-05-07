import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallMapNet(nn.Module):
    def __init__(self):
        super().__init__()

        # Encodeur
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.enc2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.enc3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.pool = nn.MaxPool2d(2)

        # Décodeur
        self.dec1 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU()
        )

        self.dec2 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU()
        )

        # Sortie : 2 heatmaps
        self.final_conv = nn.Conv2d(16, 2, kernel_size=1)

    def forward(self, x):
        input_size = x.shape[2:]

        # Encodeur
        x1 = self.enc1(x)
        p1 = self.pool(x1)

        x2 = self.enc2(p1)
        p2 = self.pool(x2)

        x3 = self.enc3(p2)
        p3 = self.pool(x3)

        # Décodeur avec tailles ciblées
        d1 = F.interpolate(p3, size=x3.shape[2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(d1)

        d2 = F.interpolate(d1, size=x2.shape[2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(d2)

        out = self.final_conv(d2)

        # Redimensionnement final exact à la taille d'entrée
        out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)

        # Valeurs entre 0 et 1
        out = torch.sigmoid(out)

        return out


if __name__ == "__main__":
    model = SmallMapNet()

    test_sizes = [
        (128, 128),
        (256, 256),
        (300, 500),
        (513, 421)
    ]

    for H, W in test_sizes:
        x = torch.randn(1, 3, H, W)
        y = model(x)

        print(f"Input : {x.shape} -> Output : {y.shape}")

        assert y.shape == (1, 2, H, W)

    print("Tous les tests sont OK.")