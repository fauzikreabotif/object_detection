# -*- coding: utf-8 -*-
"""
Created on Mon Jan 27 11:55:03 2025

@author: rizki
"""
# ===============
# ========== trained backbone  ==============
# ====== 

import torch
import torch.nn as nn
from torchvision.models.video import r3d_18

class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, activation=None):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.activation = activation if activation else nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        return x

class DetectionHead_D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DetectionHead_D, self).__init__()
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, 1 , kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, 6, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.pred(x)
        confidence = self.conv_confidence(x).reshape(
            x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4]
        ).permute(0, 2, 3, 4, 1).contiguous()

        regression = self.conv_regression(x).reshape(
            x.shape[0], 6, x.shape[2], x.shape[3], x.shape[4]
        ).permute(0, 2, 3, 4, 1).contiguous()

        confidence = torch.sigmoid(confidence)
        center = torch.sigmoid(regression[:, :, :, :, :3])
        # size = torch.exp(regression[:, :, :, :, 3:])
        size = torch.nn.functional.softplus(regression[:, :, :, :, 3:])
        regression = torch.cat([center, size], dim=4)
        return confidence, regression


class ResNetBackbone(nn.Module):
    def __init__(self, in_channels, pretrained=False):
        super(ResNetBackbone, self).__init__()
        # Load a pretrained ResNet-34 for 3D inputs
        self.backbone = r3d_18(pretrained=pretrained)
        # Modify the first convolutional layer to accept in_channels
        self.backbone.stem[0] = nn.Conv3d(
            # original : stride=(2, 2, 2), but it will produce the output size 6x6x6, you need to modify
            in_channels, 64, kernel_size=(7, 7, 7), stride=(1, 1, 1), padding=(3, 3, 3), bias=False
        )

    def forward(self, x):
        x = self.backbone.stem(x)
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        return x


class resnet_pretrained(nn.Module):
    def __init__(self, in_channel_num):
        super(resnet_pretrained, self).__init__()
        self.backbone = ResNetBackbone(in_channel_num, pretrained=True)
        self.ScaleDetections = nn.ModuleList([DetectionHead_D(512, 256)])

    def forward(self, x):
        x = self.backbone(x)
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
        return confidences, regressions

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = resnet_pretrained(3).to(device)
# x = torch.rand(4, 3, 96, 96, 96).to(device)
# # Forward pass
# confidence, regression = model(x)
# print("Confidence shape:", confidence[0].shape)  # Should match grid size
# print("Regression shape:", regression[0].shape)  # Should match grid size

# ======= from scracth:
import torch.nn as nn

class BasicBlock3D(nn.Module):
    expansion = 1  # ResNet basic block doesn't change channels

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock3D, self).__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out


class ResNet3D(nn.Module):
    def __init__(self, block, layers, in_channels=1, num_classes=None):
        super(ResNet3D, self).__init__()
        self.in_channels = 64

        # Initial convolutional layer
        # original : stride=2, we change to 1

        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        # original : stride=2, we change to 1
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # ResNet layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)## original : stride=2, we change to 1
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)## original : stride=2, we change to 1

        # If num_classes is not None, add a classification head
        if num_classes is not None:
            self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels * block.expansion),
            )

        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if hasattr(self, 'avgpool'):
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

        return x


# Detection Model with ResNet Backbone
class resnet_scratch(nn.Module):
    def __init__(self, in_channel_num):
        super(resnet_scratch, self).__init__()
        self.backbone = ResNet3D(BasicBlock3D, [3, 4, 6, 3], in_channels=in_channel_num)
        self.ScaleDetections = nn.ModuleList([DetectionHead_D(512, 256)])

    def forward(self, x):
        x = self.backbone(x)
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
        return confidences, regressions


class ResNet18_3D(nn.Module):
    def __init__(self, in_channels, layers=[2, 2, 2, 2]):
        super(ResNet18_3D, self).__init__()
        self.in_channels = 64
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )
        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

    def _make_layer(self, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels)
            )
        layers = [BasicBlock3D(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(BasicBlock3D(out_channels, out_channels))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x

class ResNet18_scratch(nn.Module):
    def __init__(self, in_channels):
        super(ResNet18_scratch, self).__init__()
        self.backbone = ResNet18_3D(in_channels)
        self.ScaleDetections = nn.ModuleList([DetectionHead_D(512, 256)])

    def forward(self, x):
        x = self.backbone(x)
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
        return confidences, regressions

# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = resnet_scratch(3).to(device)
# x = torch.rand(4, 3, 96, 96, 96).to(device)
# # Forward pass
# confidence, regression = model(x)
# print("Confidence shape:", confidence[0].shape)  # Should match grid size
# print("Regression shape:", regression[0].shape)  # Should match grid size



class resnet_unet(nn.Module): # this model required the input 64 will produce 16x16x16 output
    def __init__(self, in_channel_num):
        super(resnet_unet, self).__init__()

        # Encoder: ResNet3D as the feature extractor
        self.backbone = ResNet3D(BasicBlock3D, [3, 4, 6, 3], in_channels=in_channel_num)

        # Decoder: Upsampling path (mirrors the downsampling path)
        self.upconv4 = nn.ConvTranspose3d(512, 256, kernel_size=2, stride=2)  # 2x2x2 → 4x4x4
        self.upconv3 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)  # 4x4x4 → 8x8x8
        self.upconv2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)   # 8x8x8 → 16x16x16

        # Additional convolution layers to refine the upsampled features
        self.refine3 = CNNBlock(256, 256)  # Refinement after upconv4
        self.refine2 = CNNBlock(128, 128)  # Refinement after upconv3
        self.refine1 = CNNBlock(64, 64)    # Refinement after upconv2

        # Final detection head at 16x16x16 resolution
        self.ScaleDetections = nn.ModuleList([DetectionHead_D(64, 32)])

    def forward(self, x):
        # Encoder: Extract feature maps from ResNet3D
        enc1 = self.backbone.conv1(x)  # Initial conv layer
        enc1 = self.backbone.bn1(enc1)
        enc1 = self.backbone.relu(enc1)
        enc1 = self.backbone.maxpool(enc1)  # [B, 64, 32, 32, 32]

        enc2 = self.backbone.layer1(enc1)  # [B, 64, 32, 32, 32]
        enc3 = self.backbone.layer2(enc2)  # [B, 128, 16, 16, 16]
        enc4 = self.backbone.layer3(enc3)  # [B, 256, 8, 8, 8]
        enc5 = self.backbone.layer4(enc4)  # [B, 512, 4, 4, 4] (Deepest layer)

        # Decoder: Upsample back to 16x16x16
        x = self.upconv4(enc5)  # [B, 256, 8, 8, 8]
        x = self.refine3(x + enc4)  # Skip connection

        x = self.upconv3(x)  # [B, 128, 16, 16, 16]
        x = self.refine2(x + enc3)  # Skip connection

        x = self.upconv2(x)  # [B, 64, 16, 16, 16]
        x = self.refine1(x + enc2)  # Skip connection

        # Final detection head
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)

        return confidences, regressions


class resnet_unet_9612(nn.Module): # this model required the input 64 will produce 16x16x16 output
    def __init__(self, in_channel_num):
        super(resnet_unet, self).__init__()

        # Encoder: ResNet3D as the feature extractor
        self.backbone = ResNet3D(BasicBlock3D, [3, 4, 6, 3], in_channels=in_channel_num)

        # Decoder: Upsampling path (mirrors the downsampling path)
        self.upconv4 = nn.ConvTranspose3d(512, 256, kernel_size=2, stride=2)  # 2x2x2 → 4x4x4
        self.upconv3 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)  # 4x4x4 → 8x8x8
        self.upconv2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)   # 8x8x8 → 16x16x16

        # Additional convolution layers to refine the upsampled features
        self.refine3 = CNNBlock(256, 256)  # Refinement after upconv4
        self.refine2 = CNNBlock(128, 128)  # Refinement after upconv3
        self.refine1 = CNNBlock(64, 64)    # Refinement after upconv2

        # Final detection head at 16x16x16 resolution
        self.ScaleDetections = nn.ModuleList([DetectionHead_D(64, 32)])

    def forward(self, x):
        # Encoder: Extract feature maps from ResNet3D
        enc1 = self.backbone.conv1(x)  # Initial conv layer
        enc1 = self.backbone.bn1(enc1)
        enc1 = self.backbone.relu(enc1)
        enc1 = self.backbone.maxpool(enc1)  # [B, 64, 32, 32, 32]

        enc2 = self.backbone.layer1(enc1)  # [B, 64, 32, 32, 32]
        enc3 = self.backbone.layer2(enc2)  # [B, 128, 16, 16, 16]
        enc4 = self.backbone.layer3(enc3)  # [B, 256, 8, 8, 8]
        enc5 = self.backbone.layer4(enc4)  # [B, 512, 4, 4, 4] (Deepest layer)

        # Decoder: Upsample back to 16x16x16
        x = self.upconv4(enc5)  # [B, 256, 8, 8, 8]
        x = self.refine3(x + enc4)  # Skip connection

        x = self.upconv3(x)  # [B, 128, 16, 16, 16]
        x = self.refine2(x + enc3)  # Skip connection

        x = self.upconv2(x)  # [B, 64, 16, 16, 16]
        x = self.refine1(x + enc2)  # Skip connection

        # Final detection head
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)

        return confidences, regressions