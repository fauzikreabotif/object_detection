# -*- coding: utf-8 -*-
"""
Created on Fri Oct 25 14:49:24 2024

@author: rizki
"""

import torch
import torch.nn as nn

def createLeakyReLU(negative_slope=0.01, inplace=False):
    return nn.LeakyReLU(negative_slope=negative_slope, inplace=inplace)

class SingleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(SingleConv, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, 
                              stride=stride, padding=padding, bias=False)
        self.batchnorm = nn.BatchNorm3d(out_channels)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01, inplace=False)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.batchnorm(x)
        x = self.leaky_relu(x)
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DoubleConv, self).__init__()
        self.SingleConv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.SingleConv2 = SingleConv(out_channels, out_channels)

    def forward(self, x):
        x = self.SingleConv1(x)
        x = self.SingleConv2(x)
        return x
#Channel Attention in the ResNet using SEA
class SEAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEAttention, self).__init__()
        self.fc1 = nn.Conv3d(channels, channels // reduction, kernel_size=1)
        self.fc2 = nn.Conv3d(channels // reduction, channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Squeeze operation
        avg_out = x.mean(dim=(2, 3, 4), keepdim=True)
        # Fully connected layers with reduction and activation
        scale = self.fc1(avg_out)
        scale = self.relu(scale)
        scale = self.fc2(scale)
        scale = self.sigmoid(scale)
        # Scale the input feature maps
        return x * scale

class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock, self).__init__()
        self.Conv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.Conv2 = SingleConv(out_channels, out_channels)
        self.Conv3 = SingleConv(out_channels, out_channels)
        self.attention = SEAttention(out_channels)  # Attention module on residual part
        self.non_linearity = createLeakyReLU()
        
    def forward(self, x):
        out = self.Conv1(x)
        residual = out
        out = self.Conv2(out)
        out = self.Conv3(out)
        
        # Apply attention to the residual
        out = self.attention(out)
        
        # Add residual connection and apply non-linearity
        out += residual
        out = self.non_linearity(out)
        return out

class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(Encoder, self).__init__()
        self.basic_module = ResNetBlock(in_channels, out_channels, stride=stride)
        
    def forward(self, x):
        x = self.basic_module(x)
        return x

class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.leaky = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.leaky(x)
        return x

class DetectionHead(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DetectionHead, self).__init__()
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, 1 , kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, 6, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.pred(x)
        confidence = self.conv_confidence(x)
        
        # Regression output (center_x, center_y, center_z, width, height, depth)
        regression = self.conv_regression(x)
        
        # Apply sigmoid for classification to keep them in [0, 1]
        confidence = torch.sigmoid(confidence)
        
        # Apply sigmoid for center coordinates to keep them in [0, 1]
        center = torch.sigmoid(regression[:, :3, :, :, :])
        
        # Apply softplus for size dimensions to ensure positive values
        size = torch.nn.functional.softplus(regression[:, 3:, :, :, :])
        # size = regression[:, 3:, :, :, :]
        # Concatenate center and size
        regression = torch.cat([center, size], dim=1)
        
        return confidence, regression


class DetectionHead_T(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DetectionHead_T, self).__init__()
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, 1 , kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, 6, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.pred(x)
        confidence = self.conv_confidence(x).reshape(x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4]).permute(0, 2, 3, 4, 1).contiguous()  # (batch_size, 1)
        
        # Regression output (center_x, center_y, center_z, width, height, depth)
        regression = self.conv_regression(x).reshape(x.shape[0], 6, x.shape[2], x.shape[3], x.shape[4]).permute(0, 2, 3, 4, 1).contiguous() # regression parameters  # (batch_size, 6)
        
        # Apply sigmoid for classification to keep them in [0, 1]
        confidence = torch.sigmoid(confidence)
        
        # Apply sigmoid for center coordinates to keep them in [0, 1]
        center = torch.sigmoid(regression[:, :, :, :, :3])
        
        # Apply softplus for size dimensions to ensure positive values
        size = torch.exp(regression[:, :, :, :, 3:])
        # size = torch.nn.functional.softplus(regression[:, :, :, :, 3:])
        # size = regression[:, 3:, :, :, :]
        # Concatenate center and size
        regression = torch.cat([center, size], dim=4)
        
        return confidence, regression

class Model(nn.Module):
    def __init__(self, in_channel_num):
        super(Model, self).__init__()
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride= 1),
            Encoder(64, 128, stride= 2),
            Encoder(128, 256, stride= 2),
            Encoder(256, 512, stride= 2)
        ])
        
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_T(512, 256)
            # DetectionHead_linier(512, 256)
        ])

    def forward(self, x):
        for encoder in self.encoders:
            x = encoder(x)
        
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
            
        return confidences, regressions
