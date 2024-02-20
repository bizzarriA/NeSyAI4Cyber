import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, in_dim, out_dim, use_act=True):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        if use_act:
            self.act = nn.ReLU()
        self.use_act = use_act

    def forward(self, x):
        x = self.fc(x)
        if self.use_act:
            x = self.act(x)
        return x


class Decoder(nn.Module):
    def __init__(self, in_dim, out_dim, use_act=True):
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)
        if use_act:
            self.act = nn.ReLU()
        self.use_act = use_act

    def forward(self, x):
        x = self.fc(x)
        if self.use_act:
            x = self.act(x)
        return x


class AutoEncoder(nn.Module):
    def __init__(self, input_dim, out_dim=12):
        super().__init__()
        self.encoder = nn.Sequential(Encoder(input_dim, 500, True),
                                     Encoder(500, 500, True),
                                     Encoder(500, 2000, True),
                                     Encoder(2000, out_dim, False))
        self.decoder = nn.Sequential(Decoder(out_dim, 2000, True),
                                     Decoder(2000, 500, True),
                                     Decoder(500, 500, True),
                                     Decoder(500, input_dim, False))

    def forward(self, x):
        x = self.encoder(x)
        gen = self.decoder(x)
        return x, gen


# Creating a PyTorch class
# 28*28 ==> 9 ==> 28*28
class AEConv(torch.nn.Module):
    def __init__(self, channel=3):
        super(AEConv, self).__init__()
        self.encoder = nn.Sequential( # input [batch, 3, 32, 32] - [batch, 3, 224, 224]
            nn.Conv2d(channel, 12, 4, stride=2, padding=1),  # [batch, 12, 16, 16] - [batch, 12, 112, 112]
            nn.ReLU(),
            nn.Conv2d(12, 24, 4, stride=2, padding=1),  # [batch, 24, 8, 8] - [batch, 24, 56, 56]
            nn.ReLU(),
            nn.Conv2d(24, 48, 4, stride=2, padding=1),  # [batch, 48, 4, 4] - [batch, 48, 28, 28]
            nn.ReLU(),
            nn.Conv2d(48, 96, 4, stride=2, padding=1),  # [batch, 96, 2, 2] - [batch, 96, 14, 14]
            nn.ReLU(),
            # nn.Conv2d(96, 96, 4, stride=2, padding=1),  # - - [batch, 96, 7, 7]
            # nn.ReLU(),
            nn.Flatten(),
            nn.Linear(96*14*14, 10),
            # nn.ReLU(),
            # 10
            # nn.Softmax(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(10, 96*14*14),
            nn.ReLU(),
            nn.Unflatten(1,(96, 14, 14)),
            # nn.ConvTranspose2d(96, 96, 4, stride=2, padding=1),  # [batch, 48, 4, 4]
            # nn.ReLU(),
            nn.ConvTranspose2d(96, 48, 4, stride=2, padding=1),  # [batch, 48, 4, 4]
            nn.ReLU(),
            nn.ConvTranspose2d(48, 24, 4, stride=2, padding=1),  # [batch, 24, 8, 8]
            nn.ReLU(),
            nn.ConvTranspose2d(24, 12, 4, stride=2, padding=1),  # [batch, 12, 16, 16]
            nn.ReLU(),
            nn.ConvTranspose2d(12, 3, 4, stride=2, padding=1),  # [batch, 3, 32, 32]
            # nn.Sigmoid(),
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded


class Cluster(nn.Module):
    def __init__(self, center, alpha):
        super().__init__()
        self.center = center
        self.alpha = alpha

    def forward(self, x):
        square_dist = torch.pow(x[:, None, :] - self.center, 2).sum(dim=2)
        nom = torch.pow(1 + square_dist / self.alpha, -(self.alpha + 1) / 2)
        denom = nom.sum(dim=1, keepdim=True)
        return nom / denom


def get_p(q):
    with torch.no_grad():
        f = q.sum(dim=0, keepdim=True)
        nom = q ** 2 / f
        denom = nom.sum(dim=1, keepdim=True)
    return nom / denom


class DEC(nn.Module):
    def __init__(self, encoder, center, alpha=1):
        super().__init__()
        self.encoder = encoder
        self.cluster = Cluster(center, alpha)

    def forward(self, x):
        z = self.encoder(x)
        x = self.cluster(z)
        return x
