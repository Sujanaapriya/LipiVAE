"""Conditional VAE used by all three compared models (CVAE, beta-VAE, beta-TCVAE).

Only the LOSS differs between the models; the network is identical (Phase 2, Table 5).
"""
import torch
import torch.nn as nn


class ConditionalVAE(nn.Module):
    def __init__(self, num_classes=46, latent_dim=10, label_dim=16):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        self.label_emb = nn.Embedding(num_classes, label_dim)
        self.label_to_map = nn.Linear(label_dim, 32 * 32)      # label as an extra input channel

        # ----- encoder: 2x32x32 -> 128x4x4 -----
        self.enc = nn.Sequential(
            nn.Conv2d(2, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
        )
        self.enc_fc = nn.Sequential(nn.Linear(128 * 4 * 4 + label_dim, 256), nn.LeakyReLU(0.2))
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # ----- decoder: z + label -> 1x32x32 -----
        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim + label_dim, 256), nn.ReLU(),
            nn.Linear(256, 128 * 4 * 4), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, 2, 1),          # logits; sigmoid applied in loss / sampling
        )

    def encode(self, x, y):
        e = self.label_emb(y)
        lmap = self.label_to_map(e).view(-1, 1, 32, 32)
        h = self.enc(torch.cat([x, lmap], dim=1)).flatten(1)
        h = self.enc_fc(torch.cat([h, e], dim=1))
        return self.fc_mu(h), self.fc_logvar(h).clamp(-10, 10)

    def decode_logits(self, z, y):
        e = self.label_emb(y)
        h = self.dec_fc(torch.cat([z, e], dim=1)).view(-1, 128, 4, 4)
        return self.dec(h)

    def decode(self, z, y):
        return torch.sigmoid(self.decode_logits(z, y))

    @staticmethod
    def reparameterize(mu, logvar):
        return mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decode_logits(z, y), mu, logvar, z

    @torch.no_grad()
    def sample(self, y, scale=1.0):
        z = torch.randn(len(y), self.latent_dim, device=y.device) * scale
        return self.decode(z, y)


class SmallCNN(nn.Module):
    """OCR classifier. Also used (trained on the full real training set) as the 'judge' network
    whose 128-d penultimate features are used for FID, and to check class-consistency of samples."""

    def __init__(self, num_classes=46):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.head(self.features(x))

    @torch.no_grad()
    def embed(self, x):
        return self.features(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
