# -*- coding: utf-8 -*-
"""
Created on Mon Sep  9 12:55:41 2024

@author: rizki
"""

import torch
import torch.nn as nn

def createLeakyReLU (negative_slope=0.01, inplace=True):
    '''
    This function creates a LeakyReLU activation function with the given negative slope and inplace parameters.
    '''
    return nn.LeakyReLU(negative_slope=negative_slope, inplace=inplace)

class SingleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(SingleConv, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, 
                              stride=stride, padding=padding, bias=False)
        self.batchnorm = nn.BatchNorm3d(out_channels)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.batchnorm(x)
        x = self.leaky_relu(x)
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(DoubleConv, self).__init__()
        self.SingleConv1 = SingleConv(in_channels, out_channels // 2, stride=stride)
        self.SingleConv2 = SingleConv(out_channels // 2, out_channels)

    def forward(self, x):
        x = self.SingleConv1(x)
        x = self.SingleConv2(x)
        return x

class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(DoubleConv, self).__init__()
        self.Conv1 = SingleConv(in_channels, out_channels // 2, stride=stride)
        self.Conv2 = SingleConv(out_channels // 2, out_channels)
        self.Conv3 = SingleConv(out_channels, out_channels)
        self.non_linearity = createLeakyReLU()
        
    def forward(self, x):
        out = self.conv1(x)
        residual = out
        # residual block
        out = self.conv2(out)
        out = self.conv3(out)
        out += residual
        out = self.non_linearity(out)
        return out
    

class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Encoder, self).__init__()
        self.basic_module = DoubleConv(in_channels, out_channels, stride=stride)
        # self.basic_module = ResNetBlock(in_channels, out_channels, stride=stride)
        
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
        self.conv_regression = nn.Conv3d(out_channels, 4, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.pred(x)
        confidence = self.conv_confidence(x)
        regression = self.conv_regression(x)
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
            DetectionHead(512, 256)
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

# Example of how to create the model and move it to GPU (if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Model(1).to(device)

# Example input tensor (batch_size=1, channels=1, depth=64, height=64, width=64)
input_tensor = torch.randn(1, 1, 96, 96, 96).to(device)
confidences, regressions = model(input_tensor)

print("Confidence shape:", confidences[0].shape)
print("Regression shape:", regressions[0].shape)