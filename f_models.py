# -*- coding: utf-8 -*-
"""
Created on Tue Jan 14 10:24:10 2025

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
import torch.nn.functional as F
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

class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1, aggregation = False):
        super(Encoder, self).__init__()
        self.aggregation =aggregation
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


#======= Anedet  ================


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
        elif self.activation == 'none':
            size = regression[:, :, :, :, 3:]
        # Concatenate center and size
        regression = torch.cat([center, size], dim=4)
        
        return confidence, regression

class Model_anedet(nn.Module):
    def __init__(self, in_channel_num, activation='exp', aggregation = False):
        super(Model_anedet, self).__init__()
        self.aggregation=aggregation

        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride= 1),
            Encoder(64, 128, stride= 2),
            Encoder(128, 256, stride= 2),
            Encoder(256, 512, stride= 2)
        ])
        
        # Add aggregation only here, after last encoder block
        if aggregation:
            self.context_aggregation = FullContextAggregation(512, 512)

        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D(512, 256, activation)
        ])

    def forward(self, x):
        for encoder in self.encoders:
            x = encoder(x)

        if self.aggregation:
            x = self.context_aggregation(x) #--->> add aggregation

        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
            
        return confidences, regressions
    
    
#============ transformer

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


class Model_T(nn.Module):
    def __init__(self, in_channel_num):
        super(Model_T, self).__init__()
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


# =============== Mullti -scale ===============

class Model_multiscale(nn.Module):
    def __init__(self, in_channel_num):
        
        super(Model_multiscale, self).__init__()
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride=1),    # Smallest resolution
            Encoder(64, 128, stride=2),
            Encoder(128, 256, stride=2),
            Encoder(256, 512, stride=2), 
            Encoder(512, 1024, stride=2), 
        ])
        
        # Create Detection Heads for multi-scale predictions
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D(1024, 512),   # Detection at 64x downsampled
            DetectionHead_D(512, 256),   # Detection at 32x downsampled
            DetectionHead_D(256, 128),   # Detection at 16x downsampled
        ])

        # Upsampling and merging for multi-scale detection
        self.upsample1 = nn.ConvTranspose3d(1024, 512, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose3d(512, 256, kernel_size=2, stride=2)

    def forward(self, x):
        encoder_outputs = []
        
        # Pass through the encoder layers and store feature maps
        for encoder in self.encoders:
            x = encoder(x)
            encoder_outputs.append(x)
        
        # Perform detection at multiple scales
        confidences, regressions = [], []
        
        # Detection at the largest scale
        confidence, regression = self.ScaleDetections[0](encoder_outputs[-1])
        confidences.append(confidence)
        regressions.append(regression)
        
        # Upsample and merge for medium scale detection
        x = self.upsample1(encoder_outputs[-1]) + encoder_outputs[-2]
        confidence, regression = self.ScaleDetections[1](x)
        confidences.append(confidence)
        regressions.append(regression)
        
        # Upsample and merge for small scale detection
        x = self.upsample2(x) + encoder_outputs[-3]
        confidence, regression = self.ScaleDetections[2](x)
        confidences.append(confidence)
        regressions.append(regression)
        
        return confidences, regressions

class Model_multiscales_deepest(nn.Module):
    def __init__(self, in_channel_num):
        super(Model_multiscales_deepest, self).__init__()
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride=1),    # Smallest resolution
            Encoder(64, 128, stride=2),
            Encoder(128, 256, stride=2),
            Encoder(256, 512, stride=2), 
            Encoder(512, 1024, stride=2), 
            Encoder(1024, 2048, stride=2),
        ])
        
        # Create Detection Heads for multi-scale predictions
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D(2048, 1024),   # Detection at 64x downsampled
            DetectionHead_D(1024, 512),   # Detection at 64x downsampled
            DetectionHead_D(512, 256),   # Detection at 32x downsampled
        ])

        # Upsampling and merging for multi-scale detection
        self.upsample1 = nn.ConvTranspose3d(2048, 1024, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose3d(1024, 512, kernel_size=2, stride=2)

    def forward(self, x):
        encoder_outputs = []
        
        # Pass through the encoder layers and store feature maps
        for encoder in self.encoders:
            x = encoder(x)
            encoder_outputs.append(x)
        
        # Perform detection at multiple scales
        confidences, regressions = [], []
        
        # Detection at the largest scale
        confidence, regression = self.ScaleDetections[0](encoder_outputs[-1])
        confidences.append(confidence)
        regressions.append(regression)
        
        # Upsample and merge for medium scale detection
        x = self.upsample1(encoder_outputs[-1]) + encoder_outputs[-2]
        confidence, regression = self.ScaleDetections[1](x)
        confidences.append(confidence)
        regressions.append(regression)
        
        # Upsample and merge for small scale detection
        x = self.upsample2(x) + encoder_outputs[-3]
        confidence, regression = self.ScaleDetections[2](x)
        confidences.append(confidence)
        regressions.append(regression)
        
        return confidences, regressions



#  ========================== with mhsa
class MHSA3D(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(MHSA3D, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Reshape from (B, C, D, H, W) to (D*H*W, B, C)
        B, C, D, H, W = x.shape
        x = x.permute(2, 3, 4, 0, 1).reshape(D * H * W, B, C)

        # Apply MHSA
        attn_output, _ = self.attention(x, x, x)

        # Add & Normalize
        x = x + self.dropout(attn_output)
        x = self.norm(x)

        # Reshape back to (B, C, D, H, W)
        x = x.reshape(D, H, W, B, C).permute(3, 4, 0, 1, 2)
        return x

class EncoderWithMHSA(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, num_heads=4):
        super(EncoderWithMHSA, self).__init__()
        self.basic_module = ResNetBlock(in_channels, out_channels, stride=stride)
        self.mhsa = MHSA3D(out_channels, num_heads)

    def forward(self, x):
        x = self.basic_module(x)
        x = self.mhsa(x)
        return x

class Model_mutliscaleWithMHSA(nn.Module):
    def __init__(self, in_channel_num):
        super(Model_mutliscaleWithMHSA, self).__init__()
        self.encoders = nn.ModuleList([
            EncoderWithMHSA(in_channel_num, 64, stride=1, num_heads=4),  # Smallest resolution
            EncoderWithMHSA(64, 128, stride=2, num_heads=4),
            EncoderWithMHSA(128, 256, stride=2, num_heads=8),
            EncoderWithMHSA(256, 512, stride=2, num_heads=8)
        ])

        # Create Detection Heads for multi-scale predictions
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D(512, 256),   # Detection at 32x downsampled
            DetectionHead_D(256, 128),   # Detection at 16x downsampled
            DetectionHead_D(128, 64),    # Detection at 8x downsampled
        ])

        # Upsampling and merging for multi-scale detection
        self.upsample1 = nn.ConvTranspose3d(512, 256, kernel_size=2, stride=2)
        self.upsample2 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)

    def forward(self, x):
        encoder_outputs = []

        # Pass through the encoder layers and store feature maps
        for encoder in self.encoders:
            x = encoder(x)
            encoder_outputs.append(x)

        # Perform detection at multiple scales
        confidences, regressions = [], []

        # Detection at the largest scale
        confidence, regression = self.ScaleDetections[0](encoder_outputs[-1])
        confidences.append(confidence)
        regressions.append(regression)

        # Upsample and merge for medium scale detection
        x = self.upsample1(encoder_outputs[-1]) + encoder_outputs[-2]
        confidence, regression = self.ScaleDetections[1](x)
        confidences.append(confidence)
        regressions.append(regression)

        # Upsample and merge for small scale detection
        x = self.upsample2(x) + encoder_outputs[-3]
        confidence, regression = self.ScaleDetections[2](x)
        confidences.append(confidence)
        regressions.append(regression)

        return confidences, regressions
