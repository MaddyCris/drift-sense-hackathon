"""
Siamese CNN encoder (Residual Blocks) + sliding-window correlation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import IN_CHANNELS, FEATURE_CHANNELS, HEATMAP_SIZE

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(p=0.2)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

class SiameseCorrelationNet(nn.Module):
    def __init__(self, in_channels=IN_CHANNELS, channels=FEATURE_CHANNELS, out_size=HEATMAP_SIZE):
        super().__init__()
        self.encoder = nn.Sequential(
            ResidualBlock(in_channels, channels[0], stride=2),
            ResidualBlock(channels[0], channels[1], stride=2),
            ResidualBlock(channels[1], channels[2], stride=2)
        )
        self.out_size = out_size
        self.refine = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=0.2),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    @staticmethod
    def _correlate(search_feat, ref_feat):
        B, C, Hs, Ws = search_feat.shape
        _, _, Hr, Wr = ref_feat.shape
        search_grouped = search_feat.view(1, B * C, Hs, Ws)
        weight = ref_feat.view(B, C, Hr, Wr)
        corr = F.conv2d(search_grouped, weight, groups=B)
        return corr.view(B, 1, Hs - Hr + 1, Ws - Wr + 1)

    def forward(self, search, reference):
        search_feat = self.encoder(search)
        ref_feat = self.encoder(reference)
        corr = self._correlate(search_feat, ref_feat)
        corr = self.refine(corr)
        out = F.interpolate(corr, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)
        return torch.sigmoid(out)