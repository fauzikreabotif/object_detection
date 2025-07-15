# -*- coding: utf-8 -*-
"""
Created on Thu Nov 28 11:10:44 2024

@author: rizki
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv3DBlock(nn.Module):
    """Basic 3D Convolutional Block with Conv3D, BatchNorm3D, and ReLU."""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class Residual3DBlock(nn.Module):
    """3D Residual Block with Conv3D, BatchNorm3D, and ReLU."""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        
        # Identity mapping if input and output channels do not match
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

    def forward(self, x):
        identity = x
        if self.downsample:
            identity = self.downsample(x)
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)

class BottleneckResidual3DBlock(nn.Module):
    """3D Bottleneck Residual Block."""
    def __init__(self, in_channels, mid_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(mid_channels)
        self.conv2 = nn.Conv3d(mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(mid_channels)
        self.conv3 = nn.Conv3d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )

    def forward(self, x):
        identity = x
        if self.downsample:
            identity = self.downsample(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        out += identity
        return self.relu(out)

class ResNet3D(nn.Module):
    """3D ResNet backbone adapted from ResNet-50."""
    def __init__(self):
        super().__init__()
        self.conv1 = Conv3DBlock(1, 64, kernel_size=7, stride=2, padding=3)
        # self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 64, 3)
        self.layer2 = self._make_layer(64, 128, 4, stride=2)
        self.layer3 = self._make_layer(128, 256, 6, stride=2)
        self.layer4 = self._make_layer(256, 512, 3, stride=2)

    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        # layers = [Conv3DBlock(in_channels, out_channels, stride=stride)]
        # layers = [Residual3DBlock(in_channels, out_channels, stride=stride)] # ResNet-34 : layer1(3), layer2(4), layer3(6), layer4(3)  -> without Bottleneck
        layers = [BottleneckResidual3DBlock(in_channels, out_channels, out_channels, stride=stride)] # # ResNet-34 : layer1(3), layer2(4), layer3(6), layer4(3)  -> with Bottleneck
        for _ in range(1, blocks):
            # layers.append(Conv3DBlock(out_channels, out_channels))
            # layers.append(Residual3DBlock(out_channels, out_channels))
            layers.append(BottleneckResidual3DBlock(out_channels, out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        c1 = self.conv1(x)
        # c1 = self.maxpool(c1)  # Apply MaxPool3D here
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return c3, c4, c5  # Return feature maps for FPN


class FPN3D(nn.Module):
    """3D Feature Pyramid Network."""
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.lateral_convs = nn.ModuleList([
            nn.Conv3d(in_channels, out_channels, kernel_size=1)
            for in_channels in in_channels_list
        ])
        self.output_convs = nn.ModuleList([
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels_list
        ])

    def forward(self, feature_maps):
        p5 = self.lateral_convs[2](feature_maps[2])
        p4 = self.lateral_convs[1](feature_maps[1]) + F.interpolate(p5, scale_factor=2, mode="trilinear", align_corners=False)
        p3 = self.lateral_convs[0](feature_maps[0]) + F.interpolate(p4, scale_factor=2, mode="trilinear", align_corners=False)

        p5 = self.output_convs[2](p5)
        p4 = self.output_convs[1](p4)
        p3 = self.output_convs[0](p3)

        # print("p5:", p5.min().item(), p5.max().item())
        return p3, p4, p5


class RetinaHead3D(nn.Module):
    """3D RetinaNet Head for classification and regression."""
    def __init__(self, in_channels, num_classes, num_anchors):
        super().__init__()
        self.num_anchors = num_anchors
        self.classification_head = self._make_head(in_channels, num_classes * num_anchors)
        self.regression_head = self._make_head(in_channels, 6 * num_anchors)  # 6 for 3D bbox params

    def _make_head(self, in_channels, out_channels):
        layers = [Conv3DBlock(in_channels, in_channels) for _ in range(4)]
        layers.append(nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1))
        return nn.Sequential(*layers)

    def forward(self, features):
        classifications = []
        regressions = []
        for feature in features:
            classifications.append(self.classification_head(feature))
            regressions.append(self.regression_head(feature))
        return classifications, regressions


class RetinaNet3D(nn.Module):
    """3D RetinaNet Model."""
    def __init__(self, num_classes, num_anchors=9):
        super().__init__()
        self.backbone = ResNet3D()
        self.fpn = FPN3D([128, 256, 512], 256)  # Match output channels of ResNet
        self.head = RetinaHead3D(256, num_classes, num_anchors)

    def forward(self, x):
        # Backbone
        c3, c4, c5 = self.backbone(x)

        # FPN
        features = self.fpn([c3, c4, c5])

        # Detection Head
        classifications, regressions = self.head(features)

        return classifications, regressions


class RetinaHead3DAnchorFree(nn.Module):
    """3D RetinaNet Head for anchor-free detection."""
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.num_classes = num_classes
        self.classification_head = self._make_head(in_channels, num_classes)  # Confidence prediction
        self.regression_head = self._make_head(in_channels, 6)  # Centers and dimensions: 6 = 3 (center) + 3 (size)

    def _make_head(self, in_channels, out_channels):
        layers = [Conv3DBlock(in_channels, in_channels) for _ in range(4)]
        layers.append(nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1))
        return nn.Sequential(*layers)

    def forward(self, features):
        classifications = []
        regressions = []

        for feature in features:
            cls = self.classification_head(feature)
            reg = self.regression_head(feature)

            # Apply activations
            cls = torch.sigmoid(cls)  # Confidence between 0 and 1
            centers = torch.sigmoid(reg[:, :3])  # Normalize center coordinates
            dimensions = torch.exp(reg[:, 3:])  # Ensure positive dimensions
            regress = torch.cat([centers, dimensions], dim=1) #(batch_size, 6, 24, 24, 24)
            
            
            cls = cls.permute(0, 2, 3, 4, 1)
            regress = regress.permute(0, 2, 3, 4, 1)#(batch_size,24,24,24,6)
            
            classifications.append(cls)
            regressions.append(regress)

        return classifications, regressions


class RetinaNet3DAnchorFree(nn.Module):
    """3D RetinaNet Model for anchor-free detection."""
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = ResNet3D()
        self.fpn = FPN3D([128, 256, 512], 256)  # Match output channels of ResNet
        self.head = RetinaHead3DAnchorFree(256, num_classes)

    def forward(self, x):
        # Backbone
        c3, c4, c5 = self.backbone(x)

        # FPN
        features = self.fpn([c3, c4, c5])

        # Detection Head
        classifications, regressions = self.head(features)
        
        return classifications, regressions