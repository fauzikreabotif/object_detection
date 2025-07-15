# -*- coding: utf-8 -*-
"""
Created on Sun Jul 13 09:04:23 2025

@author: rizki
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

def conv_bn_relu(in_ch, out_ch, kernel_size=3, stride=1, padding=1):
    return nn.Sequential(
        nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=False),
        nn.BatchNorm3d(out_ch),
        nn.ReLU(inplace=True)
    )

class ResidualBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = conv_bn_relu(in_ch, out_ch, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_ch)
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out += self.shortcut(x)
        return self.relu(out)

class MedNet3D(nn.Module):
    def __init__(self, in_channels=1, base_channels=32):
        super().__init__()
        # Early downsampling (96 → 48)
        self.stem = conv_bn_relu(in_channels, base_channels, kernel_size=3, stride=1)#2

        self.encoder1 = ResidualBlock3D(base_channels, base_channels)
        self.encoder2 = ResidualBlock3D(base_channels, base_channels * 2, stride=2)  # 48 → 24
        self.encoder3 = ResidualBlock3D(base_channels * 2, base_channels * 4, stride=2)  # 24 → 12
        self.encoder4 = ResidualBlock3D(base_channels * 4, base_channels * 8, stride=2)  # New

        # Optional context block
        self.context = nn.Sequential(
            nn.Conv3d(base_channels * 8, base_channels * 8, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm3d(base_channels * 8),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.stem(x)        # [B, 32, 48, 48, 48]
        x = self.encoder1(x)    # [B, 32, 48, 48, 48]
        x = self.encoder2(x)    # [B, 64, 24, 24, 24]
        x = self.encoder3(x)    # [B, 128, 12, 12, 12]
        x = self.encoder4(x) 
        x = self.context(x)     # Optional context enhancement
        return x  # Final feature map for detection head

class FullContextAggregation(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(FullContextAggregation, self).__init__()

        # Local context: small dilation
        self.local = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=3, dilation=3, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Medium context: medium dilation
        self.medium = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=6, dilation=6, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Large context: larger dilation
        self.large = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=9, dilation=9, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Global context: global average pooling + projection
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Fuse all contexts
        self.fusion = nn.Sequential(
            nn.Conv3d(in_channels * 4, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[2:]  # (D, H, W)

        local_feat = self.local(x)
        medium_feat = self.medium(x)
        large_feat = self.large(x)

        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=size, mode='trilinear', align_corners=False)

        # Concatenate all features
        out = torch.cat([local_feat, medium_feat, large_feat, global_feat], dim=1)
        out = self.fusion(out)

        return out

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
class DetectionHead_D(nn.Module):
    def __init__(self, in_channels, out_channels, activation='exp'):
        super(DetectionHead_D, self).__init__()
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, 1 , kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, 6, kernel_size=1, bias=True)

        self.activation = activation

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
        if self.activation == 'exp':
            size = torch.exp(regression[:, :, :, :, 3:])
        elif self.activation == 'softplus':
            size = torch.nn.functional.softplus(regression[:, :, :, :, 3:])
        elif self.activation == 'sigmoid':
            size =torch.sigmoid(regression[:, :, :, :, 3:])
        elif self.activation == 'none':
            size = regression[:, :, :, :, 3:]
        # Concatenate center and size
        regression = torch.cat([center, size], dim=4)
        
        return confidence, regression

class Model_mednet(nn.Module):
    def __init__(self, in_channel_num, activation='exp', aggregation = False):
        super(Model_mednet, self).__init__()
        self.aggregation=aggregation

        self.encoders = MedNet3D(in_channels = in_channel_num, base_channels=64) #def: 32
        
        # Add aggregation only here, after last encoder block
        if aggregation:
            self.context_aggregation = FullContextAggregation(512, 512)

        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D(512, 256, activation)
        ])

    def forward(self, x):
        x = self.encoders(x)

        if self.aggregation:
            x = self.context_aggregation(x) #--->> add aggregation

        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
            
        return confidences, regressions


class QueryHead3D(nn.Module):
    def __init__(self, hidden_dim=512, num_queries=10, activation='exp'):
        super().__init__()
        self.num_queries = num_queries
        self.query_embed = nn.Embedding(num_queries, hidden_dim)

        self.attn_pool = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8, batch_first=True)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.class_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, 6)
        self.activation = activation

    def forward(self, feat_map):
        B, C, D, H, W = feat_map.shape  # e.g., [B, 512, 12, 12, 12]
        x = feat_map.flatten(2).permute(0, 2, 1)  # [B, N, C], N = D*H*W

        queries = self.query_embed.weight.unsqueeze(0).repeat(B, 1, 1)  # [B, Q, C]
        attn_out, _ = self.attn_pool(queries, x, x)  # [B, Q, C]

        x = self.ffn(attn_out)  # [B, Q, C]
        confidence = torch.sigmoid(self.class_head(x))  # [B, Q, 1]

        regression = self.reg_head(x)  # [B, Q, 6]
        center = torch.sigmoid(regression[..., :3])
        if self.activation == 'exp':
            size = torch.exp(regression[..., 3:])
        elif self.activation == 'softplus':
            size = F.softplus(regression[..., 3:])
        elif self.activation == 'sigmoid':
            size = torch.sigmoid(regression[..., 3:])
        else:
            size = regression[..., 3:]
        regression = torch.cat([center, size], dim=-1)  # [B, Q, 6]

        return confidence, regression

class Model_MedNet_Query(nn.Module):
    def __init__(self, in_channel_num=1, activation='exp', num_queries=10):
        super().__init__()
        self.backbone = MedNet3D(in_channels=in_channel_num, base_channels=64)
        self.head = QueryHead3D(hidden_dim=512, num_queries=num_queries, activation=activation)

    def forward(self, x):
        x = self.backbone(x)
        confidence, regression = self.head(x)
        return [confidence], [regression]  # Match MedNet output format
