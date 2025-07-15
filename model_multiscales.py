import torch
import torch.nn as nn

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

class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock, self).__init__()
        self.Conv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.Conv2 = SingleConv(out_channels, out_channels)
        self.Conv3 = SingleConv(out_channels, out_channels)
        self.non_linearity = nn.LeakyReLU(negative_slope=0.01)
        
    def forward(self, x):
        out = self.Conv1(x)
        residual = out
        out = self.Conv2(out)
        out = self.Conv3(out)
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

class DetectionHead_T(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DetectionHead_T, self).__init__()
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, 1, kernel_size=1, bias=True)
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
        
        # Concatenate center and size
        regression = torch.cat([center, size], dim=4)
        
        return confidence, regression

class Model(nn.Module):
    def __init__(self, in_channel_num):
        # super(Model, self).__init__()
        # self.encoders = nn.ModuleList([
        #     Encoder(in_channel_num, 64, stride=1),    # Smallest resolution
        #     Encoder(64, 128, stride=2),
        #     Encoder(128, 256, stride=2),
        #     Encoder(256, 512, stride=2)
        # ])
        
        # # Create Detection Heads for multi-scale predictions
        # self.ScaleDetections = nn.ModuleList([
        #     DetectionHead_T(512, 256),   # Detection at 32x downsampled
        #     DetectionHead_T(256, 128),   # Detection at 16x downsampled
        #     DetectionHead_T(128, 64),    # Detection at 8x downsampled
        # ])

        # # Upsampling and merging for multi-scale detection
        # self.upsample1 = nn.ConvTranspose3d(512, 256, kernel_size=2, stride=2)
        # self.upsample2 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        super(Model, self).__init__()
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride=1),    # Smallest resolution
            Encoder(64, 128, stride=2),
            Encoder(128, 256, stride=2),
            Encoder(256, 512, stride=2), 
            Encoder(512, 1024, stride=2), 
        ])
        
        # Create Detection Heads for multi-scale predictions
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_T(1024, 512),   # Detection at 64x downsampled
            DetectionHead_T(512, 256),   # Detection at 32x downsampled
            DetectionHead_T(256, 128),   # Detection at 16x downsampled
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

class Model_deepest(nn.Module):
    def __init__(self, in_channel_num):
        super(Model_deepest, self).__init__()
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
            DetectionHead_T(2048, 1024),   # Detection at 64x downsampled
            DetectionHead_T(1024, 512),   # Detection at 64x downsampled
            DetectionHead_T(512, 256),   # Detection at 32x downsampled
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

class ModelWithMHSA(nn.Module):
    def __init__(self, in_channel_num):
        super(ModelWithMHSA, self).__init__()
        self.encoders = nn.ModuleList([
            EncoderWithMHSA(in_channel_num, 64, stride=1, num_heads=4),  # Smallest resolution
            EncoderWithMHSA(64, 128, stride=2, num_heads=4),
            EncoderWithMHSA(128, 256, stride=2, num_heads=8),
            EncoderWithMHSA(256, 512, stride=2, num_heads=8)
        ])

        # Create Detection Heads for multi-scale predictions
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_T(512, 256),   # Detection at 32x downsampled
            DetectionHead_T(256, 128),   # Detection at 16x downsampled
            DetectionHead_T(128, 64),    # Detection at 8x downsampled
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