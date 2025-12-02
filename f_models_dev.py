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
    def __init__(self, in_channels, out_channels, aspp = [1,2,3]):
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
            Encoder(64, 128, stride= 2),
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
        
class DetectionHead_uncertain(nn.Module):
    def __init__(self, in_channels, out_channels, activation='exp'):
        super(DetectionHead_uncertain, self).__init__()
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, 1 , kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, 6, kernel_size=1, bias=True)
        self.conv_reg_logvar = nn.Conv3d(out_channels, 6, kernel_size=1, bias=True)
        self.activation = activation

    def forward(self, x):
        x = self.pred(x)
        confidence = self.conv_confidence(x).reshape(x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4]).permute(0, 2, 3, 4, 1).contiguous()  # (batch_size, 1)
        
        # Regression output (center_x, center_y, center_z, width, height, depth)
        regression = self.conv_regression(x).reshape(x.shape[0], 6, x.shape[2], x.shape[3], x.shape[4]).permute(0, 2, 3, 4, 1).contiguous() # regression parameters  # (batch_size, 6)
        reg_logvar = self.conv_reg_logvar(x).reshape(x.shape[0], 6, x.shape[2], x.shape[3], x.shape[4]).permute(0, 2, 3, 4, 1).contiguous()

        # Apply sigmoid for classification to keep them in [0, 1]
        confidence = torch.sigmoid(confidence)
        
        # Apply sigmoid for center coordinates to keep them in [0, 1]
        center = torch.sigmoid(regression[:, :, :, :, :3])
        
        # Apply softplus for size dimensions to ensure positive values
        size = torch.exp(regression[:, :, :, :, 3:]) # or you can use torch.nn.functional.softplus
        
        # Concatenate center and size
        regression = torch.cat([center, size], dim=4)

        reg_logvar = torch.clamp(reg_logvar, min=-5.0, max=5.0)
        
        return confidence, regression, reg_logvar


class Model_anedet_uncertain(nn.Module):
    def __init__(self, in_channel_num, activation='exp', aspp = False, swinlite = False, uncertain = False):
        super(Model_anedet_uncertain, self).__init__()
        self.aspp=aspp
        self.swinlite = swinlite
        self.uncertain = uncertain

        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride= 1),
            Encoder(64, 128, stride= 2),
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

        if self.uncertain:
            self.ScaleDetections = nn.ModuleList([
                DetectionHead_uncertain(512, 256)
            ])
        else:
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
            if self.uncertain:
                conf, reg, logvar = scale_detection(x)
                logvars.append(logvar)
            else:
                conf, reg = scale_detection(x)
            confidences.append(conf)
            regressions.append(reg)
            
        if self.uncertain:
            return confidences, regressions, logvars
        else:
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



# =============== Mullti -scale adopted from RT-DETR ===============

class BasicBlock3D(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)
class ResNet3D(nn.Module):
    def __init__(self, block, layers, in_channels=1, out_channels=512):
        super().__init__()
        self.in_planes = 64
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64, eps=1e-5),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        )
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.out_channels = out_channels

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(planes * block.expansion, eps=1e-5)
            )
        layers = [block(self.in_planes, planes, stride, downsample)]
        self.in_planes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x1 = self.layer1(x)  # conv2
        x2 = self.layer2(x1)  # conv3 [B, 128, D/8, H/8, W/8]
        x3 = self.layer3(x2)  # conv4 [B, 256, D/16, H/16, W/16] 
        x4 = self.layer4(x3)  # conv5 [B, 512, D/32, H/32, W/32]
        return x2, x3, x4  # final 3D feature map

def resnet38_3d(in_channel_num=3):
    return ResNet3D(BasicBlock3D, [3, 4, 6, 3], in_channels=in_channel_num)


class  annedet_3d(nn.Module):
    def __init__(self, in_channel_num = 3):
        super(annedet_3d, self).__init__()
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride=1),
            Encoder(64, 128, stride=2),
            Encoder(128, 256, stride=2),
            Encoder(256, 512, stride=2),
            Encoder(512, 1024, stride=2)
        ])
        
    def forward(self, x):
        x = self.encoders[0](x)
        x1 = self.encoders[1](x)  # conv2
        x2 = self.encoders[2](x1)  # conv3 [B, 128, D/4, H/4, W/4]
        x3 = self.encoders[3](x2)  # conv4 [B, 256, D/8, H/8, W/8]
        x4 = self.encoders[4](x3)  # conv5 [B, 512, D/16, H/16, W/16]

        return x2, x3, x4  # final 3D feature map


# ---------------------------
# AIFI Block (3D)
# ---------------------------
class AIFIBlock3D(nn.Module):
    def __init__(self, dim, ffn_dim):
        super().__init__()
        self.conv1 = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim)  # depthwise
        self.bn1 = nn.BatchNorm3d(dim)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(dim, dim // 4, 1),
            nn.ReLU(),
            nn.Conv3d(dim // 4, dim, 1),
            nn.Sigmoid()
        )
        self.ffn = nn.Sequential(
            nn.Conv3d(dim, ffn_dim, 1),
            nn.ReLU(),
            nn.Conv3d(ffn_dim, dim, 1)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.bn1(x)
        attn = self.channel_attn(x)
        x = x * attn
        x = self.ffn(x)
        return x + residual


# ---------------------------
# CCFF Module (Cross-Context Fusion)
# ---------------------------
class RepConv3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.conv3x3 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn3x3 = nn.BatchNorm3d(out_channels)

        self.conv1x1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, padding=0, bias=False)
        self.bn1x1 = nn.BatchNorm3d(out_channels)

        self.identity = nn.BatchNorm3d(out_channels) if in_channels == out_channels else None

    def forward(self, x):
        out = self.bn3x3(self.conv3x3(x)) + self.bn1x1(self.conv1x1(x))
        if self.identity is not None:
            out += self.identity(x)
        return F.relu(out)
class RepBlock3D(nn.Module):
    def __init__(self, channels, num_blocks=2):
        super().__init__()
        self.blocks = nn.Sequential(*[
            RepConv3D(channels, channels) for _ in range(num_blocks)
        ])

    def forward(self, x):
        return self.blocks(x)    
class FusionBlock3D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.conv2 = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        self.rep_block = RepBlock3D(out_channels)  # Define this based on your RepBlock logic

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.rep_block(self.conv2(x))
        return x1 + x2  # Element-wise add
    
class CCFF3D(nn.Module):
    def __init__(self, dims, out_channels=256):  # dims = [s3_c, s4_c, f5_c]
        super().__init__()
        self.align_s3 = nn.Conv3d(dims[0], out_channels, kernel_size=1)
        self.align_s4 = nn.Conv3d(dims[1], out_channels, kernel_size=1)
        self.align_f5 = nn.Conv3d(dims[2], out_channels, kernel_size=1)

        self.fusion = FusionBlock3D(in_channels=out_channels * 3, out_channels=out_channels)

    def forward(self, features):  # features = [s3, s4, f5]
        s3, s4, f5 = features
        s3 = self.align_s3(s3)
        s4 = self.align_s4(s4)
        f5 = self.align_f5(f5)

        fused = torch.cat([s3, s4, f5], dim=1)
        out = self.fusion(fused)
        return out

# ---------------------------
# Full RT-DETR 3D Model
# ---------------------------
class annedet_RTTR3D(nn.Module):
    def __init__(self, in_channel_num = 3, num_classes=1, resnet = False):
        super().__init__()
        if resnet: 
            self.backbone = resnet38_3d(in_channel_num = in_channel_num)  # ResNet-38
            self.aifi = AIFIBlock3D(dim=512, ffn_dim=512) #512
            self.ccff = CCFF3D(dims=[128, 256, 512], out_channels=256)  # from s3, s4, f5
            self.ScaleDetections = nn.ModuleList([
                DetectionHead_D(256, 128, activation="sigmoid")
                ])
        else:
            self.backbone = annedet_3d(in_channel_num = in_channel_num)  # ResNet-38
            self.aifi = AIFIBlock3D(dim=1024, ffn_dim=1024) #512
            self.ccff = CCFF3D(dims=[256, 512, 1024], out_channels=512)  # from s3, s4, f5
            self.ScaleDetections = nn.ModuleList([
                DetectionHead_D(512, 256, activation="sigmoid")
                ])
    def forward(self, x):
        B = x.size(0)
        
        # Backbone: S3, S4, S5

        s3, s4, s5 = self.backbone(x)  # Output: (B, C, D, H, W)
        # torch.nan_to_num(s3, nan=0.0, posinf=10.0, neginf=0.0)
        # assert torch.isfinite(s5).all(), "NaN in backbone output!"
        # AIFI: Generate F5 from S5
        f5 = self.aifi(s5)  # (B, 256, D, H, W)
        # assert torch.isfinite(f5).all(), "NaN in AIFI output!"
        # for i, f in enumerate([s3, s4, f5]):
        #     print(f"features[{i}].shape = {f.shape}")
        
        target_size = s4.shape[2:]  # D, H, W
        s3 = F.interpolate(s3, size=target_size, mode='trilinear', align_corners=False)
        f5 = F.interpolate(f5, size=target_size, mode='trilinear', align_corners=False)

        # CCFF: Fuse S3, S4, F5 → (B, 256, D, H, W)
        features = self.ccff([s3, s4, f5])# ([B, Q, N]) | ([1, 256, 6, 6, 6])
        # assert torch.isfinite(features).all(), "NaN in CCFF output!"
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(features)
            confidences.append(confidence)
            regressions.append(regression)
            
        return confidences, regressions