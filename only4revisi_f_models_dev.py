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
        
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.max_pool = nn.AdaptiveMaxPool3d(1)

        self.fc1 = nn.Conv3d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv3d(in_planes // ratio, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv3d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)

class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=4, kernel_size=7):#default ratio=8
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_planes, ratio)
        self.spatial_attention = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.channel_attention(x)
        out = out * self.spatial_attention(out)
        # out = x * self.spatial_attention(x)
        return out

class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock, self).__init__()
        self.Conv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.Conv2 = SingleConv(out_channels, out_channels)
        self.Conv3 = SingleConv(out_channels, out_channels)
        # self.cbam = CBAM(out_channels)  # <--- Add CBAM here
        self.non_linearity = createLeakyReLU()
        
    def forward(self, x):
        out = self.Conv1(x)
        residual = out
        # Residual block
        out = self.Conv2(out)
        out = self.Conv3(out)
        out += residual
        # out = self.cbam(out)  # <--- Apply CBAM
        out = self.non_linearity(out)
        return out


class ShiftedLocalBlock3D(nn.Module):
    def __init__(self, in_channels, window_size=5, shift=2):
        super().__init__()
        self.window_size = window_size
        self.shift = shift
        self.conv = nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)  # Depthwise
        self.bn = nn.BatchNorm3d(in_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        B, C, D, H, W = x.shape

        # Circular shift (wrap-around for simplicity)
        shifted = torch.roll(x, shifts=(-self.shift, -self.shift, -self.shift), dims=(2, 3, 4))

        # Local convolution inside windows (approximated by depthwise)
        out = self.conv(shifted)
        out = self.bn(out)
        out = self.relu(out)

        return out

import torch.nn.functional as F
class FullContextAggregation(nn.Module):
    def __init__(self, in_channels, out_channels, aspp = [3,6,9]):
        super(FullContextAggregation, self).__init__()
        # self.base = nn.Sequential(
        #     nn.Conv3d(in_channels, in_channels, kernel_size=1, bias=False),
        #     nn.BatchNorm3d(in_channels),
        #     nn.ReLU(inplace=True)
        # )

        # Local context: small dilation
        self.local = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=aspp[0], dilation=aspp[0], bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Medium context: medium dilation
        self.medium = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=aspp[1], dilation=aspp[1], bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

        # Large context: larger dilation
        self.large = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=aspp[2], dilation=aspp[2], bias=False),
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
        # base_feat = self.base(x)
        local_feat = self.local(x)
        medium_feat = self.medium(x)
        large_feat = self.large(x)

        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=size, mode='trilinear', align_corners=False)

        # Concatenate all features
        # out = torch.cat([base_feat, local_feat, medium_feat, large_feat, global_feat], dim=1)
        out = torch.cat([ local_feat, medium_feat, large_feat, global_feat], dim=1)
        out = self.fusion(out)

        return out

class ContextAggregation(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ContextAggregation, self).__init__()
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv3d(out_channels, out_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        context = self.global_pool(x)  # Global context vector
        context = self.fc1(context)
        context = self.relu(context)
        context = self.fc2(context)
        context = self.sigmoid(context)
        return x * context  # Feature recalibration

class LightweightLocalAggregation(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(LightweightLocalAggregation, self).__init__()
        # Using smaller kernels and reducing dilation to keep it focused on local context
        self.conv1 = nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, dilation=1, groups=in_channels, bias=False)  # Depthwise
        self.bn1 = nn.BatchNorm3d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)  # Pointwise
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)  # Depthwise convolution
        x = self.bn1(x)
        x = self.relu1(x)
        
        x = self.conv2(x)  # Pointwise convolution
        x = self.bn2(x)
        x = self.relu2(x)
        
        return x

class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1, aggregation = False):
        super(Encoder, self).__init__()
        self.aggregation =aggregation
        self.basic_module = ResNetBlock(in_channels, out_channels, stride=stride)
        # if aggregation:
        #     self.context_aggregation = LightweightLocalAggregation(out_channels, out_channels)
        
    def forward(self, x):
        x = self.basic_module(x)
        # if self.aggregation:
        #     x = self.context_aggregation(x)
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
            # print(size)
        elif self.activation == 'softplus':
            size = torch.nn.functional.softplus(regression[:, :, :, :, 3:])
        elif self.activation == 'sigmoid':
            size = torch.sigmoid(regression[:, :, :, :, 3:])    
        elif self.activation == 'none':
            size = regression[:, :, :, :, 3:]
        # Concatenate center and size
        
        regression = torch.cat([center, size], dim=4)
        
        return confidence, regression

class Model_anedet(nn.Module):
    def __init__(self, in_channel_num, activation='exp', aspp = False, swinlite = False):
        super(Model_anedet, self).__init__()
        self.aspp=aspp
        self.swinlite = swinlite

        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride= 1),
            Encoder(64, 128, stride= 2),   #======= input =64--> output =12
            Encoder(128, 256, stride= 2),
            Encoder(256, 512, stride= 2)
        ])
        
        # Add aggregation only here, after last encoder block
        if aspp:
            # self.context_aggregation = LightweightLocalAggregation(512, 512)
            self.context_aggregation = FullContextAggregation(512, 512, aspp = aspp)
        elif swinlite:
            self.shifted_block1 = ShiftedLocalBlock3D(512, shift=0)
            self.shifted_block2 = ShiftedLocalBlock3D(512, shift=2)
            self.shifted_block3 = ShiftedLocalBlock3D(512, shift=4)
            self.context_fusion = nn.Sequential(
                nn.Conv3d(512, 512, kernel_size=1, bias=False),
                nn.BatchNorm3d(512),
                nn.ReLU(inplace=True)
            )

        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D(512, 256, activation)
            # DetectionHead_linier(512, 256)
        ])

    def forward(self, x):
        for encoder in self.encoders:
            x = encoder(x)

        if self.aspp:
            x = self.context_aggregation(x) #--->> add aggregation
        elif self.swinlite:
            x1 = self.shifted_block1(x)
            x2 = self.shifted_block2(x)
            x3 = self.shifted_block3(x)
            x = x1 + x2 + x3  # Or torch.cat([...], dim=1) followed by 1×1 conv
            x = self.context_fusion(x)


        confidences, regressions, logvars = [], [], []
        for scale_detection in self.ScaleDetections:
            conf, reg = scale_detection(x)
            confidences.append(conf)
            regressions.append(reg)
            
        return confidences, regressions
    