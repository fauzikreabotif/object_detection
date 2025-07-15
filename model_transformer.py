# -*- coding: utf-8 -*-
"""
Created on Thu Oct 17 19:40:13 2024

@author: rizki
"""


import torch
import torch.nn as nn

def createLeakyReLU (negative_slope=0.01, inplace=False):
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
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01, inplace=False)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.batchnorm(x)
        x = self.leaky_relu(x)
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(DoubleConv, self).__init__()
        self.SingleConv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.SingleConv2 = SingleConv(out_channels, out_channels)

    def forward(self, x):
        x = self.SingleConv1(x)
        x = self.SingleConv2(x)
        return x

class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock, self).__init__()
        self.Conv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.Conv2 = SingleConv(out_channels, out_channels)
        self.Conv3 = SingleConv(out_channels, out_channels)
        self.non_linearity = createLeakyReLU()
        
    def forward(self, x):
        out = self.Conv1(x)
        residual = out
        # Residual block
        out = self.Conv2(out)
        out = self.Conv3(out)
        out += residual
        out = self.non_linearity(out)
        return out

class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Encoder, self).__init__()
        # self.basic_module = DoubleConv(in_channels, out_channels, stride=stride)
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

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, forward_expansion, dropout):
        super(TransformerBlock, self).__init__()
        self.attention = nn.MultiheadAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, forward_expansion * embed_size),
            nn.ReLU(),
            nn.Linear(forward_expansion * embed_size, embed_size)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        attn_output, _ = self.attention(x, x, x)
        x = self.dropout(self.norm1(attn_output + x))
        forward_output = self.feed_forward(x)
        x = self.dropout(self.norm2(forward_output + x))
        return x

class DetectionHead_T(nn.Module): #--> transformer model
    def __init__(self, in_channels, out_channels, embed_size=256, num_heads=4, forward_expansion=4, dropout=0.1):
        super(DetectionHead_T, self).__init__()
        
        # Prediction block using CNNs
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels),
            # nn.Conv3d(out_channels, embed_size, kernel_size=1)  # Ensures c = embed_size
        )
        
        # Transformer block
        self.transformer = TransformerBlock(embed_size=embed_size, heads=num_heads, forward_expansion=forward_expansion, dropout=dropout)
        
        # Output layers for confidence and regression
        self.conv_confidence = nn.Conv3d(out_channels, 1, kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, 6, kernel_size=1, bias=True)

    def forward(self, x):
        # CNN-based prediction
        x = self.pred(x)
        
        # Reshape for transformer input: (batch_size, channels, depth, height, width)
        b, c, d, h, w = x.shape
        x = x.view(b, c, -1).permute(2, 0, 1)  # Transformer expects (sequence_length, batch_size, embed_size)| (d * h * w, b, c)
        
        # Apply transformer block
        x = self.transformer(x)
        x = x.permute(1, 2, 0).view(b, c, d, h, w)  # Reshape back to original shape
        
        # Final prediction layers
        confidence = self.conv_confidence(x).reshape(b, 1, d, h, w).permute(0, 2, 3, 4, 1).contiguous()  # (batch_size, 1)
        regression = self.conv_regression(x).reshape(b, 6, d, h, w).permute(0, 2, 3, 4, 1).contiguous()  # (batch_size, 6)
        
        # Apply sigmoid for classification to keep them in [0, 1]
        confidence = torch.sigmoid(confidence)
        
        # Apply sigmoid for center coordinates to keep them in [0, 1]
        center = torch.sigmoid(regression[:, :, :, :, :3])
        
        # Apply exponential for size dimensions to ensure positive values
        size = torch.exp(regression[:, :, :, :, 3:])
        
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

# # Example of how to create the model and move it to GPU (if available)
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = Model(1).to(device)

# # Example input tensor (batch_size=1, channels=1, depth=64, height=64, width=64)
# input_tensor = torch.randn(1, 1, 96, 96, 96).to(device)
# confidences, regressions = model(input_tensor)

# print("Confidence shape:", confidences[0].shape)
# print("Regression shape:", regressions[0].shape)