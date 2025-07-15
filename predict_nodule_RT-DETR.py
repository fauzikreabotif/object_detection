# -*- coding: utf-8 -*-
"""
Created on Fri Sep 13 13:13:30 2024

@author: rizki
"""

import numpy as np
import os
from os.path import join
from skimage import io
import SimpleITK as sitk
from skimage.transform import resize
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import find_objects
import time
import SimpleITK as sitk
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes
from skimage.morphology import ball

#----------------  Model 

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

# --------------------------
# Annedet 
#---------------------------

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
        self.batchnorm = nn.BatchNorm3d(out_channels, eps=1e-4)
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

        return x3, x4  # final 3D feature map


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

class CCFF3D_2(nn.Module):
    def __init__(self, dims, out_channels=256):  # dims = [s3_c, s4_c, f5_c]
        super().__init__()
        self.align_s4 = nn.Conv3d(dims[0], out_channels, kernel_size=1)
        self.align_f5 = nn.Conv3d(dims[1], out_channels, kernel_size=1)

        self.fusion = FusionBlock3D(in_channels=out_channels * 2, out_channels=out_channels)

    def forward(self, features):  # features = [s3, s4, f5]
        s4, f5 = features
        s4 = self.align_s4(s4)
        f5 = self.align_f5(f5)

        fused = torch.cat([s4, f5], dim=1)
        out = self.fusion(fused)
        return out

# ---------------------------
# UncertaintyMinimalQuerySelector
# ---------------------------
class UncertaintyMinimalQuerySelector(nn.Module):
    def __init__(self, query_dim, num_queries):
        super().__init__()
        self.query_proj = nn.Linear(query_dim, 1)  # output uncertainty score
        self.feature_proj = nn.Linear(query_dim, 256)  # New: project to decoder dim
        self.num_queries = num_queries

    def forward(self, queries):
        """
        queries: (B, Q, C)
        Output: (B, topK, C) - queries with least uncertainty
        """

        uncertainty_scores = torch.sigmoid(self.query_proj(queries)).squeeze(-1)  # (B, Q)
        _, topk_indices = torch.topk(-uncertainty_scores, self.num_queries, dim=1)  # lowest uncertainty

        B, Q, C = queries.shape
        topk_indices_expanded = topk_indices.unsqueeze(-1).expand(-1, -1, C)
        selected_queries = torch.gather(queries, dim=1, index=topk_indices_expanded)
        
        projected_queries = self.feature_proj(selected_queries)  # [B, topK, 256]
        return projected_queries
    
class TransformerDecoder3D(nn.Module):
    def __init__(self, d_model, nhead, num_queries, num_layers=3, use_query_embed=True):
        super().__init__()
        self.use_query_embed = use_query_embed
        self.query_embed = nn.Embedding(num_queries, d_model) if use_query_embed else None
        decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, batch_first=False)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

    def forward(self, memory, external_queries=None):
        """
        memory: [B, N, C] – encoder output
        external_queries: optional – [B, num_queries, C]
        returns: [B, num_queries, C]
        """
        B = memory.size(0)
        memory = memory.permute(1, 0, 2)  # [N, B, C]

        if self.use_query_embed:
            queries = self.query_embed.weight.unsqueeze(1).repeat(1, B, 1)  # [num_queries, B, C]
        else:
            assert external_queries is not None
            queries = external_queries.permute(1, 0, 2)  # [num_queries, B, C]

        tgt = torch.zeros_like(queries)
        output = self.decoder(tgt, memory)
        return output.permute(1, 0, 2)  # [B, num_queries, C]

# ---------------------------
# Detection Head
# ---------------------------
class DetectionHead(nn.Module):
    def __init__(self, in_dim, num_classes=1):
        super().__init__()

        self.conf_layer = nn.Linear(in_dim, num_classes)
        self.reg_layer = nn.Linear(in_dim, 6)

        # ⬇️ Custom weight initialization
        nn.init.normal_(self.conf_layer.weight, mean=0.0, std=0.01)  # Smaller stddev
        nn.init.constant_(self.conf_layer.bias, 0.0)

        nn.init.normal_(self.reg_layer.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.reg_layer.bias, 0.0)

        self.confidence = nn.Sequential(
            self.conf_layer,
            nn.Sigmoid()  
        )
        self.regression = nn.Sequential(
            self.reg_layer,
            nn.Sigmoid()  # Only if your outputs are normalized
        )

    def forward(self, x):
        """
        x: [B, num_queries, C]
        returns:
          - confidences: [B, num_queries, 1]
          - boxes: [B, num_queries, 6]
        """
        confidences = self.confidence(x)
        boxes = self.regression(x)
        return confidences, boxes


# ---------------------------
# Full RT-DETR 3D Model
# ---------------------------
class RTDETR3D(nn.Module):
    def __init__(self, in_channel_num = 3, num_classes=1, num_queries=100, resnet=True):
        super().__init__()
        self.resnet = resnet
        if self.resnet:
            self.backbone = resnet38_3d(in_channel_num = in_channel_num)  # ResNet-38
            self.aifi = AIFIBlock3D(dim=512, ffn_dim=512) #512
            self.ccff = CCFF3D(dims=[128, 256, 512], out_channels=256)  # from s3, s4, f5
            self.query_selector = UncertaintyMinimalQuerySelector(query_dim=256, num_queries=num_queries)
            self.decoder = TransformerDecoder3D(d_model=256, nhead=8, num_queries=num_queries, num_layers=3)
            self.head = DetectionHead(in_dim=256, num_classes=num_classes)
        else:
            self.backbone = annedet_3d(in_channel_num = in_channel_num)
            self.aifi = AIFIBlock3D(dim=1024, ffn_dim=1024) 
            self.ccff = CCFF3D_2(dims=[512, 1024], out_channels=512)  # from s4, f5 -> annedet
            self.query_selector = UncertaintyMinimalQuerySelector(query_dim=512, num_queries=num_queries)
            # self.decoder = TransformerDecoder3D(d_model=512, nhead=8, num_queries=num_queries, num_layers=3)
            self.decoder = TransformerDecoder3D(d_model=512, nhead=8, num_queries=num_queries, use_query_embed=True)
            self.head = DetectionHead(in_dim=512, num_classes=num_classes)
        

    def forward(self, x):
        B = x.size(0)
        
        # Backbone: S3, S4, S5
        if self.resnet:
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

        else:
            s4, s5 = self.backbone(x)
            f5 = self.aifi(s5)
            target_size = s4.shape[2:] 
            f5 = F.interpolate(f5, size=target_size, mode='trilinear', align_corners=False)
            features = self.ccff([s4, f5])

        features_flat = features.flatten(2).transpose(1, 2)  # [1,216, 256]# [B, N, C]
        selected_queries = self.query_selector(features_flat)   # [B, 256, num_queries] # [B, num_queries, C]
        # assert torch.isfinite(selected_queries).all(), "NaN in query selector output!"

        # decoded = self.decoder(selected_queries)  # or use queries as input if decoder supports
        decoded = self.decoder(features_flat, external_queries=selected_queries)
    
        # assert torch.isfinite(decoded).all(), "NaN in decoder output!"
        # Prediction head
        logits, boxes = self.head(decoded)  # (B, Q, 1), (B, Q, 6)
        # assert torch.isfinite(logits).all(), "NaN in logits!"
        return logits, boxes
    
#-------------------------


def post_process_lung_mask(lung_mask, structure_size=3):
    """
    Post-process lung mask using morphological closing to fill small holes and smooth boundaries.
    
    Args:
        lung_mask (numpy array): The binary lung mask (1 for lung, 0 for background).
        structure_size (int): Size of the structuring element for closing (default=3).
        
    Returns:
        numpy array: Post-processed binary lung mask.
    """
    # Create a spherical structuring element
    struct_elem = ball(structure_size)

    # Apply morphological closing to smooth out holes and gaps
    # closed_lung_mask = binary_closing(lung_mask, structure=struct_elem)
    closed_lung_mask = binary_dilation(lung_mask, structure=struct_elem)
    closed_lung_mask = binary_fill_holes(closed_lung_mask)
    
    return closed_lung_mask

def get_voxel_spacing_from_mhd(mhd_file_name):
    reader = sitk.ImageFileReader()
    reader.SetFileName(mhd_file_name)
    reader.ReadImageInformation()
    return reader.GetSpacing()


def do_normalization(in_volume, in_range, out_range=[0.0, 1.0]):
    dst_volume = np.copy(in_volume)
    slope = (float(out_range[1]) - float(out_range[0]))\
            / (float(in_range[1]) - float(in_range[0]))
    dst_volume = (dst_volume.astype(np.float64) - float(in_range[0])) * slope \
                 + float(out_range[0])
    dst_volume[dst_volume < out_range[0]] = out_range[0]
    dst_volume[dst_volume > out_range[1]] = out_range[1]
    return dst_volume

def extract_real_center_from_mask(labeled_mask):
    """
    Extract bounding boxes from a 3D binary mask and return them in 
    (center_z, center_y, center_x, depth, height, width) format.
    
    Args:
        labeled_mask (np.ndarray): A 3D labeled mask where non-zero values represent the region of interest.
        
    Returns:
        List of tuples: Each tuple contains (center_z, center_y, center_x, depth, height, width) for a bounding box.
    """
    # Get unique labels (ignore the background, typically labeled as 0)
    unique_labels = np.unique(labeled_mask)
    non_zero_labels = unique_labels[unique_labels != 0]  # Ignoring the background

    # List to hold bounding boxes
    bounding_boxes = []

    for label in non_zero_labels:
        component_mask = (labeled_mask == label)
        slices = find_objects(component_mask)

        for sl in slices:
            # Extract the bounding box in (z, y, x) order
            zmin, zmax = sl[0].start, sl[0].stop
            ymin, ymax = sl[1].start, sl[1].stop
            xmin, xmax = sl[2].start, sl[2].stop

            # Compute the center coordinates
            center_z = (zmin + zmax - 1) / 2.0
            center_y = (ymin + ymax - 1) / 2.0
            center_x = (xmin + xmax - 1) / 2.0

            # Compute the dimensions
            depth = zmax - zmin
            height = ymax - ymin
            width = xmax - xmin

            # Append the result in (center_z, center_y, center_x, depth, height, width) format
            bounding_boxes.append((center_z, center_y, center_x, depth, height, width))
    
    return bounding_boxes, non_zero_labels

def normalize_bounding_box_center(bbox, mask_shape):
    """
    Normalize a bounding box based on the mask dimensions.
    
    Args:
        bbox (tuple): The bounding box coordinates in the format (center_z, center_y, center_x, depth, height, width).
        mask_shape (tuple): The shape of the mask (depth, height, width).
        
    Returns:
        Tuple: Normalized bounding box coordinates (normalized_center_z, normalized_center_y, normalized_center_x, 
                                                  normalized_depth, normalized_height, normalized_width).
    """
    center_z, center_y, center_x, depth, height, width = bbox
    D, H, W = mask_shape
    
    # Normalize the center and size in (z, y, x) order
    normalized_center_z = center_z / D
    normalized_center_y = center_y / H
    normalized_center_x = center_x / W
    normalized_depth = depth / D
    normalized_height = height / H
    normalized_width = width / W
    
    return normalized_center_z, normalized_center_y, normalized_center_x, normalized_depth, normalized_height, normalized_width

def denormalize_bounding_box_center(norm_bbox, mask_shape):
    """
    Denormalize a bounding box based on the mask dimensions.

    Args:
        norm_bbox (tuple): Normalized bounding box coordinates in the format 
            (normalized_center_z, normalized_center_y, normalized_center_x, 
             normalized_depth, normalized_height, normalized_width).
        mask_shape (tuple): The shape of the mask (depth, height, width).

    Returns:
        Tuple: Denormalized bounding box coordinates in the format 
            (center_z, center_y, center_x, depth, height, width).
    """
    norm_cz, norm_cy, norm_cx, norm_d, norm_h, norm_w = norm_bbox
    D, H, W = mask_shape

    center_z = norm_cz * D
    center_y = norm_cy * H
    center_x = norm_cx * W
    depth = norm_d * D
    height = norm_h * H
    width = norm_w * W

    return center_z, center_y, center_x, depth, height, width

def convert_center_to_corners(bbox):
    """
    Convert 3D bounding box from center format to corner format.
    
    Args:
        bbox (tuple): A bounding box in (center_z, center_y, center_x, depth, height, width) format.
        
    Returns:
        A tuple in (zmin, ymin, xmin, zmax, ymax, xmax) format.
    """
    center_z, center_y, center_x, depth, height, width = bbox
    zmin = center_z - depth / 2
    zmax = center_z + depth / 2
    ymin = center_y - height / 2
    ymax = center_y + height / 2
    xmin = center_x - width / 2
    xmax = center_x + width / 2
    return zmin, ymin, xmin, zmax, ymax, xmax

def remove_small_boxes(boxes, scores, min_size=5):
    """
    Remove small boxes based on a minimum size threshold.

    Args:
        boxes (np.ndarray): Bounding boxes of shape [N, 6] in (cx, cy, cz, dx, dy, dz) format.
        scores (np.ndarray): Confidence scores of shape [N].
        min_size (float): Minimum size for (dx, dy, dz). Boxes smaller than this in any dimension are removed.

    Returns:
        tuple: Filtered (boxes, scores).
    """
    # Compute sizes along each dimension
    sizes = boxes[:, 3:]  # Extract dx, dy, dz

    # Check if any dimension is smaller than the threshold
    valid_mask = np.all(sizes >= min_size, axis=1)

    return boxes[valid_mask], scores[valid_mask]

def remove_large_boxes(boxes, scores, max_size=60):
    """
    Remove small boxes based on a minimum size threshold.

    Args:
        boxes (np.ndarray): Bounding boxes of shape [N, 6] in (cx, cy, cz, dx, dy, dz) format.
        scores (np.ndarray): Confidence scores of shape [N].
        min_size (float): Minimum size for (dx, dy, dz). Boxes smaller than this in any dimension are removed.

    Returns:
        tuple: Filtered (boxes, scores).
    """
    # Compute sizes along each dimension
    sizes = boxes[:, 3:]  # Extract dx, dy, dz

    # Check if any dimension is smaller than the threshold
    valid_mask = np.all(sizes <= max_size, axis=1)

    return boxes[valid_mask], scores[valid_mask]


def nms_3d_optimized_GPU(bboxes, confidences, iou_threshold=0.5):
    """
    Perform Non-Maximum Suppression (NMS) on 3D bounding boxes using PyTorch and GPU acceleration.

    Args:
        bboxes (torch.Tensor): Bounding boxes of shape [N, 6] in (cx, cy, cz, dx, dy, dz) format.
        confidences (torch.Tensor): Confidence scores of shape [N].
        iou_threshold (float): IoU threshold for suppression.

    Returns:
        torch.Tensor: Indices of the remaining boxes after NMS.
    """
    device = bboxes.device  # Ensure all operations happen on the same device
    assert bboxes.shape[1] == 6, "Bboxes should be of shape [N, 6] in (cx, cy, cz, dx, dy, dz) format"
    
    # Convert to corner format
    bboxes_corners = torch.cat([bboxes[:, :3] - bboxes[:, 3:] / 2,  # xmin, ymin, zmin
                                bboxes[:, :3] + bboxes[:, 3:] / 2], dim=1)  # xmax, ymax, zmax
    
    # Sort by confidence
    sorted_indices = torch.argsort(confidences, descending=True)
    bboxes_corners = bboxes_corners[sorted_indices]
    confidences = confidences[sorted_indices]
    
    # Calculate box volumes
    box_volumes = (bboxes_corners[:, 3] - bboxes_corners[:, 0]) * \
                  (bboxes_corners[:, 4] - bboxes_corners[:, 1]) * \
                  (bboxes_corners[:, 5] - bboxes_corners[:, 2])
    
    # Perform NMS
    keep = []
    for i in range(bboxes_corners.size(0)):
        current_box = bboxes_corners[i].unsqueeze(0)
        
        # Skip if the box overlaps too much with previously selected boxes
        if len(keep) > 0:
            prev_boxes = bboxes_corners[keep]
            max_xyz = torch.min(current_box[:, 3:], prev_boxes[:, 3:])
            min_xyz = torch.max(current_box[:, :3], prev_boxes[:, :3])
            intersection = (max_xyz - min_xyz).clamp(min=0)
            intersection_volume = intersection[:, 0] * intersection[:, 1] * intersection[:, 2]
            
            union_volume = box_volumes[i] + box_volumes[torch.tensor(keep)] - intersection_volume
            iou = intersection_volume / union_volume
            
            if (iou > iou_threshold).any():
                continue
        
        # Add current box to keep list
        keep.append(i)

    return sorted_indices[torch.tensor(keep, dtype=torch.long, device=device)]


def create_gt_masks_for_case(gt_labels):
    """
    Create ground truth masks and radii for a single case.

    Args:
        gt_labels (numpy array): 3D ground truth label volume with dimensions (D, H, W).
                                 Each unique integer corresponds to a label (0 is background).

    Returns:
        list: Pixel positions for each label in the case (excluding background).
              Each element is a numpy array of shape (num_pixels, 3) representing (z, y, x).
        numpy array: Radii for each label in the case. Array of shape (num_labels,).
    """
    case_masks = []  # To store masks for this case
    case_radii = []  # To store radii for this case

    # Get unique labels, ignoring the background (label 0)
    unique_labels = np.unique(gt_labels)
    unique_labels = unique_labels[unique_labels != 0]

    for label in unique_labels:
        # Get the positions of all pixels belonging to this label
        label_positions = np.argwhere(gt_labels == label)  # Shape: (num_pixels, 3)
        case_masks.append(label_positions)

        # Compute the center of gravity
        cog = label_positions.mean(axis=0)

        # Calculate the radius (max distance from COG to any pixel in the region)
        distances = np.sqrt(np.sum((label_positions - cog) ** 2, axis=1))
        radius = distances.max()
        case_radii.append(radius)

    return case_masks, np.array(case_radii)
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as patches
import matplotlib.pyplot as plt

def visualize_predictions_with_confidence(image, predictions, confidence_scores, ground_truth, slice_idx):
    """
    Visualize predictions and ground truth bounding boxes overlaid on the original image.
    
    Parameters:
        image (ndarray): 3D array (depth x height x width), the original image.
        predictions (list): List of predicted bounding boxes, format: [zmin, xmin, ymin, zmax, xmax, ymax].
        confidence_scores (list): List of confidence scores corresponding to each prediction.
        ground_truth (list): List of ground truth bounding boxes, format: [zmin, xmin, ymin, zmax, xmax, ymax].
    """
    # for slice_idx in range(image.shape[0]):  # Iterate through slices
    # Initialize a plot for the current slice
    plt.figure(figsize=(8, 8))
    plt.imshow(image[slice_idx], cmap='gray')
    plt.title(f"Slice {slice_idx}")
    
    # Plot predicted bounding boxes (red) with confidence scores
    for bbox, conf in zip(predictions, confidence_scores):
        zmin, xmin, ymin, zmax, xmax, ymax = bbox
        if zmin <= slice_idx <= zmax:  # Check if the bbox overlaps the slice
            rect = patches.Rectangle(
                (ymin, xmin),  # Bottom-left corner (flip x and y)
                ymax - ymin,   # Width (ymax - ymin)
                xmax - xmin,   # Height (xmax - xmin)
                linewidth=2, edgecolor='red', facecolor='none'
            )
            plt.gca().add_patch(rect)  # Add rectangle to the plot
            # plt.text(
            #     ymin, xmin - 5, f"{conf:.2f}", color='yellow',
            #     fontsize=8, bbox=dict(facecolor='black', alpha=0.5, edgecolor='none')
            # )
            # Compute center of the bounding box
            # center_x = (xmin + xmax) / 2
            # center_y = (ymin + ymax) / 2
             
            # # Plot red dot at center
            # plt.scatter(center_y, center_x, color='red', s=20, marker='o')
            
    # Plot ground truth bounding boxes (green)
    for bbox in ground_truth:
        zmin, xmin, ymin, zmax, xmax, ymax = bbox
        if zmin <= slice_idx <= zmax:  # Check if the bbox overlaps the slice
            rect = patches.Rectangle(
                (ymin, xmin),  # Bottom-left corner (flip x and y)
                ymax - ymin,   # Width (ymax - ymin)
                xmax - xmin,   # Height (xmax - xmin)
                linewidth=2, edgecolor='green', facecolor='none', linestyle='--'
            )
            plt.gca().add_patch(rect)  # Add rectangle to the plot
            
    # Display the plot
    plt.axis('off')
    plt.show()


root_data = r'D:\Lung_data\lung_cad_npz_data\LungCT_1mm_180913'
root_output = r'\\192.168.10.21\home\bleeding_data_alanysis\RTDETR\Lung3-rest'
# root_output = r'D:\Repositories\yoloDet\data'
voi_size = 96
half_width = int(voi_size*0.5)# // 2
in_value_range = [[-1000,0]]
basic_thres = 0.5
in_channel_num = 1
voi_size = 96
resnet = True
n_model = 'last'
in_channel_num = n_ch = len(in_value_range)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = RTDETR3D(in_channel_num = in_channel_num, num_classes=1, num_queries=10, resnet = resnet).to(device)
model.load_state_dict(torch.load(join(root_output, n_model+"_model.pth")))
model.eval()
#load the test list name
in_path_list = []
with open(join(root_data, 'LungCT_1mm_180913_test_LIDC_list.txt'), 'r') as fp:
    for line in fp:
        in_path_list.append(line.rstrip('\r\n'))


multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
for it, ids in enumerate(in_path_list):
    print(it)
    # it = 0; ids = in_path_list[it]
    org_volume = io.imread(join(root_data, ids, 'original_iso1.0.mhd'), plugin='simpleitk')
    org_mask = io.imread(join(root_data, ids, 'lung_mask_iso1.0.mhd'), plugin='simpleitk')
    org_label = io.imread(join(root_data, ids, 'answer_iso1.0.mhd'), plugin='simpleitk')
    voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'original_iso1.0.mhd'))
    
    org_mask = post_process_lung_mask(org_mask>0, structure_size=5)
    
    t = time.time()
    gt_bbx, n_labels = extract_real_center_from_mask(org_label)
    gt_bbx = np.array(gt_bbx)
    
    z, x, y = np.array(org_volume.shape)
    
    normalized_volume = np.empty([0, z, x, y]).astype(np.float16)
    for nch in range(n_ch):#we add a function for multi-channel input. 
        tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch]).astype(np.float16)
        # tmp_normalized_volume[org_mask<1] = 0
        normalized_volume = np.concatenate((normalized_volume, tmp_normalized_volume[np.newaxis, :, :, :]), axis=0)
    del tmp_normalized_volume
    
    # padding 
    pad_width = ((0,0),
                 (0, half_width),
                 (0, half_width),
                 (0, half_width))
    normalized_volume = np.pad(normalized_volume,
                               pad_width=pad_width,
                               mode='edge')
    padded_size = normalized_volume.shape[1:]

    # get voi settings
    mask_pos = np.where(org_mask > 0)

    mask_bounding_box = np.zeros([2, 3], dtype='int')
    mask_bounding_box[0, 0] = np.min(mask_pos[0])
    mask_bounding_box[0, 1] = np.min(mask_pos[1])
    mask_bounding_box[0, 2] = np.min(mask_pos[2])
    mask_bounding_box[1, 0] = np.max(mask_pos[0])
    mask_bounding_box[1, 1] = np.max(mask_pos[1])
    mask_bounding_box[1, 2] = np.max(mask_pos[2])

    extract_org = np.array([np.max([0, mask_bounding_box[0, 0] - half_width]),
                            np.max([0, mask_bounding_box[0, 1] - half_width]),
                            np.max([0, mask_bounding_box[0, 2] - half_width])])

    voi_num = np.zeros(3, dtype='int')

    # print(mask_bounding_box)

    voi_num[0] = (mask_bounding_box[1, 0] - extract_org[0] + 1) // half_width - 1
    if (mask_bounding_box[1, 0] - extract_org[0] + 1) % voi_size != 0:
        voi_num[0] += 1

    voi_num[1] = (mask_bounding_box[1, 1] - extract_org[1] + 1) // half_width - 1
    if (mask_bounding_box[1, 1] - extract_org[1] + 1) % voi_size != 0:
        voi_num[1] += 1

    voi_num[2] = (mask_bounding_box[1, 2] - extract_org[2] + 1) // half_width - 1
    if (mask_bounding_box[1, 2] - extract_org[2] + 1) % voi_size != 0:
        voi_num[2] += 1

    total_voi_num = np.prod(voi_num)

    # split to VOIs
    # test_data = np.zeros([total_voi_num, n_ch, voi_size, voi_size, voi_size]).astype(np.float16)
    start_pos_s = np.zeros([total_voi_num, 3], dtype=np.uint16)
    voi_cnt = 0
    real_bbx_hasil = []; confi_hasil = []
    for k in range(voi_num[0]):
        z_start = extract_org[0] + half_width * k
        for j in range(voi_num[1]):
            y_start = extract_org[1] + half_width * j
            for i in range(voi_num[2]):
                x_start = extract_org[2] + half_width * i
                start_pos_s[voi_cnt] = [z_start, y_start, x_start]
                voi_cnt += 1
                
                test_data =  torch.from_numpy(normalized_volume[:,
                                     z_start:z_start + voi_size,
                                     y_start:y_start + voi_size,
                                     x_start:x_start + voi_size])
                with torch.no_grad():
                    classification, position = model(test_data.unsqueeze(0).to(device, dtype=torch.float))
                
                clas = classification[0,:,0].cpu().numpy()
                pos = position[0].cpu().numpy()
                print(np.max(clas))
                if not np.max(clas)>basic_thres:
                    continue
                else: 
                    raise ValueError("a should be nonzero")
                    
                
                
                    
                    
                clas = clas[clas>basic_thres]
                pos = pos[clas>basic_thres,:]
                
                denormalize_bounding_box_center()
                    
                for i_s, iscale in enumerate(grid_size):
                    clas = classification[i_s][0].cpu().numpy()
                    pos = position[i_s][0].cpu().numpy()
                    if not np.max(clas)>basic_thres:
                        continue
                    
                    real_bbx_hasi, confi_hasi = reverse_3d_grid_to_real_bboxes_anchor(pos, clas, norm_anchor, grid_size=iscale, mask_shape=(96, 96, 96), mode = mode)
                    
                    real_bbx_hasi = np.array(real_bbx_hasi)
                    real_bbx_hasi[:,:3] = real_bbx_hasi[:,:3]+[z_start, y_start, x_start]# add with the start potition to get the potition in original input 
                    
                    real_bbx_hasil+=list(real_bbx_hasi)
                    confi_hasil+=confi_hasi

    fil_tresh = np.array(confi_hasil) > basic_thres
    real_bbx_hasil = np.array(real_bbx_hasil, dtype = np.float16)[fil_tresh]
    confi_hasil = np.array(confi_hasil, dtype = np.float16)[fil_tresh]   
    ##################################
    del normalized_volume
    times.append(time.time()-t)
    multi_classifications.append(confi_hasil)
    multi_bboxes.append(real_bbx_hasil)
    multi_gt_bboxes.append(gt_bbx)
    
    #==============  coba ============
    # multi_mask = io.imread(join(root_data, ids, 'mutimask.mhd'), plugin='simpleitk')
    # s = confi_hasil>0.9
    # p_classifications = confi_hasil[s]
    # p_bboxes = real_bbx_hasil[s]
    
    # p_bboxes, p_classifications = remove_small_boxes(p_bboxes, p_classifications, min_size=5)
    # p_bboxes, p_classifications = remove_large_boxes(p_bboxes, p_classifications, max_size=90)
    
    # ss = []
    # for ik, bbi in  enumerate(p_bboxes):
    #     zz = z-1 if round(bbi[0])>z-1 else round(bbi[0])
    #     xx = x-1 if round(bbi[1])>x-1 else round(bbi[1])
    #     yy = y-1 if round(bbi[2])>y-1 else round(bbi[2])
    #     # if org_mask[zz, xx, yy] == 1:
    #     if org_mask[zz, xx, yy] == 1 and multi_mask[zz, xx, yy] == 0  :
    #         ss.append(ik)
    # ss = np.array(ss)
    # p_classifications = p_classifications[ss]
    # p_bboxes = p_bboxes[ss]
    
    # bounding_boxes_gpu = torch.tensor(p_bboxes, dtype=torch.float32).cuda().to(device)
    # classifications_gpu = torch.tensor(p_classifications, dtype=torch.float32).cuda().to(device)
    # keep = nms_3d_optimized_GPU(bounding_boxes_gpu, classifications_gpu, iou_threshold=0.1)
    # keep = keep.cpu().numpy()
    # bbx_center = p_bboxes[keep]
    # confident  = p_classifications[keep]
    
    # # ===== showing 
    # pbbx = np.array([convert_center_to_corners(bbox) for bbox in np.array(bbx_center)])
    # gt_bbx_corner = np.array([convert_center_to_corners(bbox) for bbox in np.array(gt_bbx)])
    # org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
    
    # normalized_volume = do_normalization(org_volume, [-100, 200])
    
    # gt_bx = np.array([np.int16(np.mean(mask,0)) for mask in gt_masks])
    # for si in range(10, z , 10):
    #     visualize_predictions_with_confidence(normalized_volume, pbbx, confident, gt_bbx_corner, si)
    # for yi in gt_bx[:,0]:
    #     for si in range(yi-5, yi+5,2):
    #         visualize_predictions_with_confidence(normalized_volume, pbbx, confident, gt_bbx_corner, si)
    
    
np.savez(join(root_output,  n_model+f'_{basic_thres}_test_withoutnms.npz'), confidences = multi_classifications, bbox = multi_bboxes, gt = multi_gt_bboxes, time = times)


def extract_voi_center(volume, voi_size=(96, 96, 96)):
    """
    Extract a VOI from the center of the volume.

    Args:
        volume (np.ndarray or torch.Tensor): 3D volume of shape (D, H, W)
        voi_size (tuple): Desired VOI size (d, h, w)

    Returns:
        VOI of shape (d, h, w)
    """
    D, H, W = volume.shape
    d, h, w = voi_size

    start_z = (D - d) // 2
    start_y = (H - h) // 2
    start_x = (W - w) // 2

    end_z = start_z + d
    end_y = start_y + h
    end_x = start_x + w

    return volume[start_z:end_z, start_y:end_y, start_x:end_x]
#COBA dengan VOI val
data_val = np.load(r'D:\LIDC-IDRI_Data\validation_npz\positive_vois\LIDC-IDRI-0797_0_voi_0.npz')
ct_val = data_val['ct'].astype(np.float32)
ct_val = torch.from_numpy(extract_voi_center(ct_val[0])[np.newaxis,np.newaxis,])

with torch.no_grad():
    classification, position = model(ct_val.to(device, dtype=torch.float))



