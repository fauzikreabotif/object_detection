# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 14:21:51 2025

@author: rizki
"""


import numpy as np
import os
from os.path import join
from skimage import io
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from scipy.ndimage import find_objects
os.chdir(r'D:\Repositories\yoloDet')
import data_augmentation
import torch.nn.functional as F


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
    
# ---------------------------
# Transformer Decoder (Simplified)
# ---------------------------
# class TransformerDecoder3D(nn.Module):
#     def __init__(self, d_model, nhead, num_queries, num_layers=3):
#         super().__init__()
#         self.query_embed = nn.Embedding(num_queries, d_model)
#         decoder_layer = nn.TransformerDecoderLayer(d_model, nhead, batch_first=False)
#         self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

#     def forward(self, memory):
#         """
#         memory: [B, Q, C] -> converted to [Q, B, C] for transformer
#         returns: [B, num_queries, C]
#         """
#         B = memory.size(0)
#         memory = memory.permute(1, 0, 2)  # [DHW, B, C]
#         # print(memory.shape)
#         queries = self.query_embed.weight.unsqueeze(1).repeat(1, B, 1)  # [num_queries, B, C]
#         tgt = torch.zeros_like(queries)  # [num_queries, B, C]
#         output = self.decoder(tgt, memory)  # [num_queries, B, C]
#         return output.permute(1, 0, 2)  # [B, num_queries, C]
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
        self.confidence = nn.Sequential(
            nn.Linear(in_dim, num_classes),
            nn.Sigmoid()
        )
        self.regression = nn.Sequential(
            nn.Linear(in_dim, 6),  # (cx, cy, cz, dx, dy, dz)
            nn.Sigmoid()  # normalize to [0,1] if you're using normalized coords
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

    
#================================= 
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
    
    return bounding_boxes

def compute_3d_iou(box1, box2):
    """
    Compute 3D IoU between two bounding boxes.
    
    Args:
        box1, box2: Tuples (z, y, x, depth, height, width).
        
    Returns:
        IoU: Intersection over Union value.
    """
    z1, y1, x1, d1, h1, w1 = box1
    z2, y2, x2, d2, h2, w2 = box2

    zmin = max(z1 - d1 / 2, z2 - d2 / 2)
    zmax = min(z1 + d1 / 2, z2 + d2 / 2)
    ymin = max(y1 - h1 / 2, y2 - h2 / 2)
    ymax = min(y1 + h1 / 2, y2 + h2 / 2)
    xmin = max(x1 - w1 / 2, x2 - w2 / 2)
    xmax = min(x1 + w1 / 2, x2 + w2 / 2)

    inter_vol = max(0, zmax - zmin) * max(0, ymax - ymin) * max(0, xmax - xmin)
    vol1 = d1 * h1 * w1
    vol2 = d2 * h2 * w2
    union_vol = vol1 + vol2 - inter_vol

    return inter_vol / union_vol if union_vol > 0 else 0 


import pandas as pd

def record_loss(loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, file_path="training_losses.xlsx"):
    # Prepare the loss data for the current epoch
    loss_data = {
        'Epoch': epoch,
        'Total Loss': avg_total_loss,
        'Confidence Loss': avg_conf_loss,
        'Center Loss': avg_loss_coord,
        'Dim Loss': avg_loss_dims
    }
    
    # Append the current epoch's loss data to the records
    loss_records.append(loss_data)
    
    # Convert the list of records to a DataFrame
    df = pd.DataFrame(loss_records)
    
    # Write the DataFrame to an Excel file (overwrite the file each time)
    df.to_excel(file_path, index=False)

import torch
import numpy as np
from torch.utils.data import Dataset
def custom_collate(batch):
    data = torch.stack([x[0] for x in batch])
    targets = [x[1] for x in batch]
    return data, targets
class Custom3DDatasetFromNumpy_multiscale(Dataset):
    def __init__(self, data_array, mask_list, num_classes=1):
        self.data_array = data_array  # [N, C, D, H, W]
        self.mask_list = mask_list    # list of 3D masks (binary or labeled)
        self.num_classes = num_classes

    def __len__(self):
        return self.data_array.shape[0]

    def __getitem__(self, idx):
        data = self.data_array[idx]             # [C, D, H, W]
        mask = self.mask_list[idx][0]           # [D, H, W]

        # Relabel mask to ensure distinct connected components
        mask2 = np.zeros_like(mask, dtype=np.uint8)
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels != 0]
        for ci, cc in enumerate(unique_labels):
            mask2[mask == cc] = ci + 1
        mask = mask2.copy()

        # Extract and normalize bounding boxes
        if np.sum(mask) == 0:
            normalized_bboxes = []
        else:
            real_bbx = extract_real_center_from_mask(mask)  # returns (cz, cy, cx, dz, dy, dx)
            normalized_bboxes = [normalize_bounding_box_center(bbox, mask.shape) for bbox in real_bbx]

        # Convert data to float32 tensor
        data_tensor = torch.tensor(data, dtype=torch.float32)

        # Build target dictionary
        if len(normalized_bboxes) > 0:
            boxes_tensor = torch.tensor(normalized_bboxes, dtype=torch.float32)  # shape: [N, 6]
            
            # One-hot encode labels
            labels_tensor = torch.zeros((len(normalized_bboxes), self.num_classes), dtype=torch.float32)
            labels_tensor[:, 0] = 1.0  # Class 0 is foreground class (you can adjust if needed)
        else:
            boxes_tensor = torch.zeros((0, 6), dtype=torch.float32)
            labels_tensor = torch.zeros((0, self.num_classes), dtype=torch.float32)

        target = {
            "boxes": boxes_tensor,    # [N, 6]
            "labels": labels_tensor   # [N, num_classes]
        }

        return data_tensor, target

from scipy.optimize import linear_sum_assignment

# === UTILS ===
def box_cxcyczwhd_to_xyzxyz(boxes):
    # Input: (cz, cy, cx, dz, dy, dx)
    c_z, c_y, c_x, d, h, w = boxes.unbind(-1)
    z1 = c_z - 0.5 * d
    y1 = c_y - 0.5 * h
    x1 = c_x - 0.5 * w
    z2 = c_z + 0.5 * d
    y2 = c_y + 0.5 * h
    x2 = c_x + 0.5 * w
    return torch.stack([z1, y1, x1, z2, y2, x2], dim=-1)

def generalized_box_iou_3d(boxes1, boxes2):
    # Both boxes are (N, 6) in (z1, y1, x1, z2, y2, x2)
    # N = boxes1.shape[0]
    # M = boxes2.shape[0]

    # Intersection
    max_min = torch.max(boxes1[:, None, :3], boxes2[:, :3])
    min_max = torch.min(boxes1[:, None, 3:], boxes2[:, 3:])
    inter_dims = (min_max - max_min).clamp(min=0)
    inter_vol = inter_dims[:, :, 0] * inter_dims[:, :, 1] * inter_dims[:, :, 2]

    # Volumes
    vol1 = torch.prod(boxes1[:, 3:] - boxes1[:, :3], dim=1)
    vol2 = torch.prod(boxes2[:, 3:] - boxes2[:, :3], dim=1)
    union = vol1[:, None] + vol2 - inter_vol

    iou = inter_vol / union

    # Enclosing box
    enclosing_min = torch.min(boxes1[:, None, :3], boxes2[:, :3])
    enclosing_max = torch.max(boxes1[:, None, 3:], boxes2[:, 3:])
    enclosing_dims = (enclosing_max - enclosing_min).clamp(min=0)
    enclosing_vol = enclosing_dims[:, :, 0] * enclosing_dims[:, :, 1] * enclosing_dims[:, :, 2]

    giou = iou - (enclosing_vol - union) / enclosing_vol
    return giou

# === MATCHER ===
# class HungarianMatcher3D(nn.Module):
#     def __init__(self, cost_class=1.0, cost_bbox=1.0, cost_giou=1.0):
#         super().__init__()
#         self.cost_class = cost_class
#         self.cost_bbox = cost_bbox
#         self.cost_giou = cost_giou

#     @torch.no_grad()
#     def forward(self, outputs, targets):
#         bs, num_queries = outputs['pred_logits'].shape[:2]
#         out_prob = outputs['pred_logits'].squeeze(-1)                # [B, Q]
#         out_bbox = outputs['pred_boxes']                         # [B, Q, 6]
    
#         indices = []
#         for b in range(bs):
#             pred_probs = out_prob[b]                      # [Q] → e.g., [10]
#             tgt_labels = targets[b]['labels'].float().squeeze(-1)  # [T] → e.g., [2]
        
#             # Expand to [Q, T] manually
#             pred_probs_exp = pred_probs.unsqueeze(1).expand(-1, tgt_labels.size(0))     # [10, 2]
#             tgt_labels_exp = tgt_labels.unsqueeze(0).expand(pred_probs.size(0), -1)     # [10, 2]
        
#             class_cost = F.binary_cross_entropy(pred_probs_exp, tgt_labels_exp, reduction='none')  # ✅ [10, 2]
#             tgt_bbox = targets[b]['boxes']                       # [T, 6]
#             bbox_cost = torch.cdist(out_bbox[b], tgt_bbox, p=1)
    
#             bbox1 = box_cxcyczwhd_to_xyzxyz(out_bbox[b])
#             bbox2 = box_cxcyczwhd_to_xyzxyz(tgt_bbox)
#             giou_cost = -generalized_box_iou_3d(bbox1, bbox2)
    
#             total_cost = self.cost_class * class_cost + self.cost_bbox * bbox_cost + self.cost_giou * giou_cost
#             i, j = linear_sum_assignment(total_cost.cpu())
#             indices.append((torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)))
    
#         return indices

class HungarianMatcher3D(nn.Module):
    def __init__(self, cost_class=1.0, cost_center=1.0, cost_size=1.0):
        super().__init__()
        self.cost_class = cost_class
        self.cost_center = cost_center
        self.cost_size = cost_size

    @torch.no_grad()
    def forward(self, outputs, targets):
        bs, num_queries = outputs['pred_logits'].shape[:2]
        out_prob = outputs['pred_logits'].squeeze(-1)  # [B, Q]
        out_bbox = outputs['pred_boxes']              # [B, Q, 6]

        indices = []
        for b in range(bs):
            pred_probs = out_prob[b]  # [Q]
            tgt_labels = targets[b]['labels'].float().squeeze(-1)  # [T]
            tgt_bbox = targets[b]['boxes']  # [T, 6]

            # Expand class cost to [Q, T]
            pred_probs_exp = pred_probs.unsqueeze(1).expand(-1, tgt_labels.size(0))     # [Q, T]
            tgt_labels_exp = tgt_labels.unsqueeze(0).expand(pred_probs.size(0), -1)     # [Q, T]

            class_cost = F.binary_cross_entropy(pred_probs_exp, tgt_labels_exp, reduction='none')

            # Split box into center and size
            pred_center = out_bbox[b][:, :3]  # [Q, 3]
            tgt_center = tgt_bbox[:, :3]      # [T, 3]
            cost_center = torch.cdist(pred_center, tgt_center, p=1)

            pred_size = out_bbox[b][:, 3:]    # [Q, 3]
            tgt_size = tgt_bbox[:, 3:]        # [T, 3]
            cost_size = torch.cdist(pred_size, tgt_size, p=1)

            # Total cost
            total_cost = (
                self.cost_class * class_cost +
                self.cost_center * cost_center +
                self.cost_size * cost_size
            )

            i, j = linear_sum_assignment(total_cost.cpu())
            indices.append((torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)))

        return indices
# === LOSS ===
def focal_loss(inputs, targets, alpha=0.25, gamma=2.0, reduction='mean'):
    BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
    pt = torch.exp(-BCE_loss)  # prevents nans when probability is 0
    focal_term = (1 - pt) ** gamma
    loss = alpha * focal_term * BCE_loss

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss
class SetCriterion3D(nn.Module):
    def __init__(self, matcher, weight_dict, eos_coef=0.1):
        super().__init__()
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef

        # Class weights: [not-object=0, object=1]
        self.register_buffer('empty_weight', torch.tensor([eos_coef, 1.0]))

    def _get_src_permutation_idx(self, indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def loss_labels(self, outputs, targets, indices):
        src_logits = outputs['pred_logits'].squeeze(-1)  # [B, Q]

        target_classes = torch.zeros_like(src_logits)  # default: no-object
        idx = self._get_src_permutation_idx(indices)

        target_classes_o = torch.cat([
            targets[b]['labels'][j].float().squeeze(-1)
            for b, (_, j) in enumerate(indices)
        ])

        target_classes[idx] = target_classes_o

        loss_ce = F.binary_cross_entropy_with_logits(src_logits, target_classes, weight=self.empty_weight[target_classes.long()])
        # loss_ce = focal_loss(src_logits, target_classes, alpha=0.25, gamma=2.0)
        return {'loss_ce': loss_ce}

    # def loss_boxes(self, outputs, targets, indices):
    #     idx = self._get_src_permutation_idx(indices)
    #     src_boxes = outputs['pred_boxes'][idx]  # [total_matched, 6]
    #     target_boxes = torch.cat([targets[b]['boxes'][j] for b, (_, j) in enumerate(indices)], dim=0)

    #     loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none').mean()

    #     src_xyz = box_cxcyczwhd_to_xyzxyz(src_boxes)
    #     tgt_xyz = box_cxcyczwhd_to_xyzxyz(target_boxes)
    #     loss_giou = 1 - torch.diag(generalized_box_iou_3d(src_xyz, tgt_xyz)).mean()

    #     return {'loss_bbox': loss_bbox, 'loss_giou': loss_giou}
    def loss_boxes(self, outputs, targets, indices):
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]  # [total_matched, 6]
        target_boxes = torch.cat([targets[b]['boxes'][j] for b, (_, j) in enumerate(indices)], dim=0)

        # Split
        src_centers = src_boxes[:, :3]
        tgt_centers = target_boxes[:, :3]
        src_sizes = src_boxes[:, 3:]
        tgt_sizes = target_boxes[:, 3:]

        loss_center = F.l1_loss(src_centers, tgt_centers, reduction='none').mean()
        loss_size = F.l1_loss(src_sizes, tgt_sizes, reduction='none').mean()

        return {'loss_center': loss_center, 'loss_size': loss_size}

    def forward(self, outputs, targets):
        indices = self.matcher(outputs, targets)

        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices))
        losses.update(self.loss_boxes(outputs, targets, indices))

        total_loss = sum(self.weight_dict[k] * losses[k] for k in losses if k in self.weight_dict)
        losses['loss_total'] = total_loss
        return losses

# import yaml
# import argparse
# add = r'D:\RTDETR\nodule_experiment\training_for_test1.yml'
# with open(add) as fp:
#     config = yaml.safe_load(fp)
# time_stamp = config['time_stamp']

# in_channel_num = config['network']['channel']
# voi_size = config['network']['voi_size']

# balance_loss = config['training']['balance_loss']
# optimizer_type = config['training']['optimizer_type']
# learning_rate = config['training']['learning_rate']
# batch_size = config['training']['batch_size']
# num_epochs = config['training']['max_epochs']
# augmentation_num = config['training']['augmentation_num']
# schedule = config['training']['schedule']

# data_train = np.load(config['data_path']['training_file_name'][0])['data'].astype(np.float32)
# for ni in config['data_path']['training_file_name'][1:]:
#     data_train = np.concatenate((data_train, np.load(ni)['data'].astype(np.float32)), axis=0)
# data_train = data_train[:,np.newaxis,...]

# gt_train = np.load(config['data_path']['training_file_name'][0])['label'].astype(np.uint8)
# for ni in config['data_path']['training_file_name'][1:]:
#     gt_train = np.concatenate((gt_train, np.load(ni)['label'].astype(np.uint8)), axis=0)
# gt_train = gt_train[:,np.newaxis,...]

# data_val = np.load(config['data_path']['validation_file_name'])['data'].astype(np.float32)
# data_val = data_val[:,np.newaxis,...]
# gt_val = np.load(config['data_path']['validation_file_name'])['label'].astype(np.uint8)
# gt_val = gt_val[:,np.newaxis,...]
# print(data_train.shape)
# print(gt_train.shape)
# print(data_val.shape)
# print(gt_val.shape)   

# root_output = join(config['data_path']['out_path'],time_stamp)


in_channel_num = 1
voi_size = 96

learning_rate = 0.001
batch_size = 4
num_epochs = 100
augmentation_num = 4
schedule = True
resnet = True
root_npz = 'D:\\Lung_data\\lung_cad_npz_data\\'
root_output ='D:\\RTDETR\\nodule_experiment'

data_train = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['data'].astype(np.float32)
data_train = data_train[:,np.newaxis,...]
gt_train = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['label'].astype(np.uint8)
gt_train = gt_train[:,np.newaxis,...]

data_val = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w96_aug4.npz'))['data'].astype(np.float32)
data_val = data_val[:,np.newaxis,...]
gt_val = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w96_aug4.npz'))['label'].astype(np.uint8)
gt_val = gt_val[:,np.newaxis,...]

print(data_train.shape)
print(gt_train.shape)
print(data_val.shape)
print(gt_val.shape)   


if not os.path.exists(root_output):
    # Create the folder
    os.makedirs(root_output)
    print(f"Folder created: {root_output}")
else:
    print(f"Folder already exists: {root_output}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# model name : -> anedet, anedet_transform
model = RTDETR3D(in_channel_num = in_channel_num, num_classes=1, num_queries=10, resnet = resnet).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

#==== LOss 
num_classes = 1  # binary classification (bleeding vs no bleeding)
# matcher = HungarianMatcher3D(cost_class=1.0, cost_bbox=1.0, cost_giou=1.0)
matcher = HungarianMatcher3D(cost_class=1.0, cost_center=1.0, cost_size=1.0)
# weight_dict = {"loss_ce": 1.0, "loss_bbox": 0.5, "loss_giou": 0.5}
weight_dict = {
    'loss_ce': 1.0,           # for classification/confidence
    'loss_center': 1.0,       # for (cx, cy, cz)
    'loss_size': 1.0          # for (dx, dy, dz)
}
criterion = SetCriterion3D(matcher=matcher, weight_dict=weight_dict, eos_coef=0.1)


# Scheduler to decrease learning rate every 10 epochs by a factor of 0.1

# Define the learning rate scheduler
if schedule:
        # Parameters
    base_lr = learning_rate
    min_lr = 0.00001
    warmup_epochs = 5

    import math
    def cosine_with_warmup_and_min_lr(epoch):
        if epoch < warmup_epochs:
            # Linear warmup from min_lr to base_lr
            return (epoch / warmup_epochs) * ((base_lr - min_lr) / base_lr) + (min_lr / base_lr)
        else:
            cosine_decay = 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / (num_epochs - warmup_epochs)))
            return (min_lr + (base_lr - min_lr) * cosine_decay) / base_lr
    # Scheduler that uses the above lambda function
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_with_warmup_and_min_lr)

# Early stopping parameters
best_val_loss = float('inf')  # Start with the worst possible loss
epochs_no_improve = 0  # Counter for how many epochs since the last improvement

train_loss_records=[]
val_loss_records=[]
best_val_loss = 1000
for epoch in range(num_epochs):
    for param_group in optimizer.param_groups:
        print(f"Learning rate: {param_group['lr']}")
    print(f"Epoch [{epoch}/{num_epochs}] ")

    augmented_data, augmented_label = data_augmentation.get_data(data_train,
                                gt_train,
                                voi_size = voi_size,
                                augmentation_num = 3,
                                shift_max = 16,
                                do_zoom=False,
                                do_rotation90=True,
                                shuffle=True)
    augmented_data = augmented_data.astype(np.float16)
    augmented_label = augmented_label.astype(np.float16)
    
    training_dataset = Custom3DDatasetFromNumpy_multiscale(augmented_data, augmented_label, num_classes=1, )
    # data, target = training_dataset[0]
    training_loader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate)
    
    
    # training

    # Initialize accumulators 
    total_loss_epoch = 0.0
    conf_loss_epoch = 0.0
    coord_loss_epoch = 0.0
    dims_loss_epoch = 0.0
    num_batches = len(training_loader)
    
    model.train()
    for batch_idx, (data, targets) in enumerate(training_loader):
        data = data.to(device)
           
        output_classifications, output_positions = model(data)
        if not torch.isfinite(output_classifications).all():
            print("⚠️ Warning: NaN or Inf detected in model output - output_classifications!")
        # decoded = torch.nan_to_num(decoded, nan=0.0, posinf=10.0, neginf=0.0)

        outputs = {
                    "pred_logits": output_classifications.cpu(),  # (B, Q, 1or num_class)
                    "pred_boxes": output_positions.cpu()    # (B, Q, 6)
                }
        if torch.isnan(output_classifications).any() or torch.isinf(output_classifications).any():
            print("NaN or Inf detected in pred_probs")
        if output_classifications.min().item() < 0 or output_classifications.max().item()>1:
            print("pred_probs range:", output_classifications.min().item(), output_classifications.max().item())
        for ii in targets:
            ii = ii['labels']
            if ii.min().item() < 0 or ii.max().item()>1:
                print("target_probs range:", ii.min().item(), ii.max().item())

        loss_dict = criterion(outputs, targets)
        total_loss = loss_dict['loss_total']
        
        # Backpropagation
        total_loss.backward() 
        optimizer.step()  # Update model parameters
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    
        # Accumulate losses
        total_loss_epoch += total_loss.item()
        conf_loss_epoch += loss_dict.get('loss_ce', torch.tensor(0.)).item()
        coord_loss_epoch += loss_dict.get('loss_center', torch.tensor(0.)).item()
        dims_loss_epoch += loss_dict.get('loss_size', torch.tensor(0.)).item()
    
    # Compute average losses for the epoch
    avg_total_loss = total_loss_epoch / num_batches
    avg_conf_loss = conf_loss_epoch / num_batches
    avg_loss_coord = coord_loss_epoch / num_batches
    avg_loss_dims = dims_loss_epoch / num_batches

    
    # Optionally, print or save the losses
    print(f"training - Avg Total Loss: {avg_total_loss:.4f}, ")
    
    # Optionally, record to a file
    record_loss(train_loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, 
                file_path=join(root_output, "training_losses.xlsx"))
    

    # Update the learning rate according to the scheduler
    if schedule:
        scheduler.step()  # Update learning rate based on epoch number
    
    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # Clear unused memory and free GPU memory
    # torch.cuda.empty_cache()
    del augmented_data, augmented_label
    # gc.collect()

    # ============================================
    #=============   VALIDATING   =================
    # data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
    # data_tmp = data_tmp[:,np.newaxis,...]
    # gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
    # gt_tmp = gt_tmp[:,np.newaxis,...]
    
    augmented_data, augmented_label = data_augmentation.get_data(data_val,
                                gt_val,
                                voi_size = voi_size,
                                augmentation_num = 0,
                                shuffle=False)
    augmented_data = augmented_data.astype(np.float16)
    augmented_label = augmented_label.astype(np.float16)
    
    # del data_tmp, gt_tmp
    validation_dataset = Custom3DDatasetFromNumpy_multiscale(augmented_data, augmented_label, num_classes=1)
    # data, target = validation_dataset[0]
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False, collate_fn=custom_collate)
    
    # Initialize accumulators
    total_loss_epoch = 0.0
    conf_loss_epoch = 0.0
    coord_loss_epoch = 0.0
    dims_loss_epoch = 0.0
    num_batches_val = len(validation_dataset)
    
    model.eval()
    for batch_idx, (data, targets) in enumerate(validation_loader):
        with torch.no_grad():  # Disable gradient calculation for validation
            data = data.to(device)
           
        output_classifications, output_positions = model(data)
        outputs = {
                    "pred_logits": output_classifications.cpu(),  # (B, Q, 1)
                    "pred_boxes": output_positions.cpu()    # (B, Q, 6)
                }
        
        loss_dict = criterion(outputs, targets)
        
        # Accumulate losses
        total_loss_epoch += total_loss.item()
        conf_loss_epoch += loss_dict.get('loss_ce', torch.tensor(0.)).item()
        coord_loss_epoch += loss_dict.get('loss_center', torch.tensor(0.)).item()
        dims_loss_epoch += loss_dict.get('loss_size', torch.tensor(0.)).item()
    
    # Compute average losses for the epoch
    avg_val_total_loss = total_loss_epoch / num_batches
    avg_total_loss = total_loss_epoch / num_batches
    avg_conf_loss = conf_loss_epoch / num_batches
    avg_loss_coord = coord_loss_epoch / num_batches
    avg_loss_dims = dims_loss_epoch / num_batches
    # Optionally, print or save the losses
    print(f" Validation => - Avg Total Loss: {avg_val_total_loss:.4f}, ")
    
    # Optionally, record to a file
    record_loss(val_loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, 
                file_path=join(root_output, "val_losses.xlsx"))

    # Early stopping check
    if avg_val_total_loss < best_val_loss:
        best_val_loss = avg_val_total_loss
        epochs_no_improve = 0  # Reset the counter if improvement
        torch.save(model.state_dict(), join(root_output, "best_model.pth"))
    else:
        epochs_no_improve += 1

    torch.save(model.state_dict(), join(root_output, "last_model.pth"))

    # if epochs_no_improve == 100:
    #     torch.save(model.state_dict(), join(root_output, "100_model.pth"))

    # if epochs_no_improve == patience:
    #     print("Early stopping triggered.")
    #     break  # Exit the training loop

    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # Clear unused memory and free GPU memory
    # torch.cuda.empty_cache()
    del augmented_data, augmented_label
    
    

