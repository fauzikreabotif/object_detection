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
from scipy.ndimage import find_objects
import time
import SimpleITK as sitk
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes
from skimage.morphology import ball

#----------------  Model 

def createLeakyReLU (negative_slope=0.01, inplace=False):
    '''
    This function creates a LeakyReLU activation function with the given negative slope and inplace parameters.
    '''
    return nn.LeakyReLU(negative_slope=negative_slope, inplace=inplace)

import torch.nn.functional as F
class FullContextAggregation(nn.Module):
    def __init__(self, in_channels, out_channels, aspp = [1,2,3]):
        super(FullContextAggregation, self).__init__()
        self.base = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True)
        )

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
            nn.Conv3d(in_channels * 5, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[2:]  # (D, H, W)
        base_feat = self.base(x)
        local_feat = self.local(x)
        medium_feat = self.medium(x)
        large_feat = self.large(x)

        global_feat = self.global_pool(x)
        global_feat = F.interpolate(global_feat, size=size, mode='trilinear', align_corners=False)

        # Concatenate all features
        out = torch.cat([base_feat, local_feat, medium_feat, large_feat, global_feat], dim=1)
        out = self.fusion(out)

        return out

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


class DetectionHead_D_Anchors(nn.Module):
    def __init__(self, in_channels, out_channels, num_anchors):
        super(DetectionHead_D_Anchors, self).__init__()
        self.num_anchors = num_anchors
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, num_anchors, kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, num_anchors * 6, kernel_size=1, bias=True)  # 6 params per anchor

    def forward(self, x):
        x = self.pred(x)
        batch_size, _, D, H, W = x.shape
    
        # Confidence scores for each anchor → [B, A, D, H, W] → permute to [B, D, H, W, A, 1]
        confidence = self.conv_confidence(x).view(batch_size, self.num_anchors, D, H, W)
        confidence = confidence.permute(0, 2, 3, 4, 1)  # [B, D, H, W, A]
    
        # Regression output (6 values per anchor) → [B, A*6, D, H, W]
        regression = self.conv_regression(x).view(batch_size, self.num_anchors, 6, D, H, W)
        regression = regression.permute(0, 3, 4, 5, 1, 2)  # [B, D, H, W, A, 6]
    
        # Apply activations
        confidence = torch.sigmoid(confidence)
        regression[..., :3] = torch.sigmoid(regression[..., :3])  # Center (x,y,z) between 0-1
        regression[..., 3:] = torch.exp(regression[..., 3:])      # Size (w,h,d) positive
    
        return confidence, regression



class Model_anedet_Anchors(nn.Module):
    def __init__(self, in_channel_num, num_anchors, aspp = False):
        super(Model_anedet_Anchors, self).__init__()
        self.num_anchors = num_anchors
        self.aspp = aspp
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride=1),
            Encoder(64, 128, stride=2),
            Encoder(128, 256, stride=2),
            Encoder(256, 512, stride=2)
        ])
        if aspp:
            # self.context_aggregation = LightweightLocalAggregation(512, 512)
            self.context_aggregation = FullContextAggregation(512, 512, aspp = aspp)

        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D_Anchors(512, 256, num_anchors)
        ])

    def forward(self, x):
        for encoder in self.encoders:
            x = encoder(x)

        if self.aspp:
            x = self.context_aggregation(x) #--->> add aggregation
        
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
            
        return confidences, regressions 
    
#-------------------------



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


def center_create_3d_grid_gt_separate(norm_bboxes, grid_size=12):
    """
    Create ground truth tensors for position (regression) and object existence (classification).
    
    Args:
        norm_bboxes: normalized bounding boxes (list) -> [(center_z, center_y, center_x, depth, height, width)]
        grid_size: Number of cells in each dimension (e.g., 12 for a 12x12x12 grid).
        
    Returns:
        Two ground truth tensors:
        - position_gt: Tensor of size (grid_size, grid_size, grid_size, 6) for position regression (center_z, center_y, center_x, depth, height, width).
        - classification_gt: Tensor of size (grid_size, grid_size, grid_size, 1) for classification (object existence: 1 or 0).
    """
    # Initialize ground truth tensors
    position_gt = np.zeros((grid_size, grid_size, grid_size, 6))  # For center and size (z, y, x, d, h, w)
    classification_gt = np.zeros((grid_size, grid_size, grid_size, 1))  # For object existence (1 or 0)
    
    # Assign values for each normalized bounding box
    for bbx in norm_bboxes:
        center_z, center_y, center_x, depth, height, width = bbx
        
        # Determine which grid cell the object belongs to
        grid_cell_z = int(center_z * grid_size)
        grid_cell_y = int(center_y * grid_size)
        grid_cell_x = int(center_x * grid_size)
    
        # Ensure grid indices are within bounds
        grid_cell_z = min(grid_cell_z, grid_size - 1)
        grid_cell_y = min(grid_cell_y, grid_size - 1)
        grid_cell_x = min(grid_cell_x, grid_size - 1)
    
        # Fill the position ground truth with normalized center and dimensions
        position_gt[grid_cell_z, grid_cell_y, grid_cell_x] = [
            center_z, center_y, center_x,  # Normalized center of the object
            depth, height, width           # Normalized depth, height, width
        ]
    
        # Fill the classification ground truth with the object existence flag
        classification_gt[grid_cell_z, grid_cell_y, grid_cell_x] = [1]  # Object exists
    
    return position_gt, classification_gt


def denormalize_bounding_box_center(norm_bbox, mask_shape):
    """
    Denormalize a bounding box based on the original mask dimensions.
    
    Args:
        norm_bbox (tuple): The normalized bounding box coordinates (normalized_center_z, normalized_center_y, normalized_center_x, 
                           normalized_depth, normalized_height, normalized_width).
        mask_shape (tuple): The shape of the original mask (depth, height, width).
        
    Returns:
        Tuple: Real bounding box coordinates (center_z, center_y, center_x, depth, height, width).
    """
    norm_center_z, norm_center_y, norm_center_x, norm_depth, norm_height, norm_width = norm_bbox
    D, H, W = mask_shape
    
    # Denormalize the center and size in (z, y, x) order
    center_z = norm_center_z * D
    center_y = norm_center_y * H
    center_x = norm_center_x * W
    depth = norm_depth * D
    height = norm_height * H
    width = norm_width * W
    
    return center_z, center_y, center_x, depth, height, width

def reverse_3d_grid_to_real_bboxes(position_gt, classification_gt, grid_size=12, mask_shape=(96, 96, 96)):
    """
    Convert the 3D grid back into a list of real bounding boxes.
    
    Args:
        position_gt: Ground truth tensor of size (grid_size, grid_size, grid_size, 6) with 
                     normalized center coordinates and dimensions.
        classification_gt: Ground truth tensor of size (grid_size, grid_size, grid_size, 1) indicating object existence.
        grid_size: Number of cells in each dimension (e.g., 12 for a 12x12x12 grid).
        mask_shape: The shape of the original mask (depth, height, width) before normalization.
        
    Returns:
        A list of real bounding boxes in the format [(center_z, center_y, center_x, depth, height, width)].
    """
    bboxes = []
    confidences = []
    # Iterate through the grid cells
    for z in range(grid_size):
        for y in range(grid_size):
            for x in range(grid_size):
                # Check if there is an object in the current grid cell
                if classification_gt[z, y, x, 0] >0:
                    # Extract normalized center and dimensions from position_gt
                    norm_center_z, norm_center_y, norm_center_x, norm_depth, norm_height, norm_width = position_gt[z, y, x]
                    
                    # Denormalize the bounding box
                    bbox = denormalize_bounding_box_center(
                        (norm_center_z, norm_center_y, norm_center_x, norm_depth, norm_height, norm_width),
                        mask_shape
                    )
                    
                    # Append the denormalized bounding box to the list
                    bboxes.append(bbox)
                    confidences.append(classification_gt[z, y, x, 0])
    
    return bboxes, confidences

def reverse_3d_grid_to_real_bboxes_anchor(bbox_preds, conf_preds, norm_anchors, grid_size=12, mask_shape=(96, 96, 96), conf_thresh=0.5, mode = 'default'):
    """
    Convert anchor-based predictions from a 3D grid to real bounding boxes using NumPy.

    Args:
        bbox_preds (np.ndarray): shape (G, G, G, A, 6) - [dx, dy, dz, w, h, d]
        conf_preds (np.ndarray): shape (G, G, G, A) - confidence scores
        norm_anchors (np.ndarray): shape (A, 3) - normalized anchors (w, h, d)
        grid_size (int): number of grid cells per axis (G)
        mask_shape (tuple): original image shape (D, H, W)
        conf_thresh (float): confidence threshold

    Returns:
        List of bounding boxes (cz, cy, cx, d, h, w)
        List of confidences
    """
    G = grid_size
    A = anchors.shape[0]
    D, H, W = mask_shape

    # Build the grid (G, G, G, 1, 3)
    grid_z, grid_y, grid_x = np.meshgrid(
        np.arange(G), np.arange(G), np.arange(G), indexing='ij'
    )
    grid = np.stack([grid_x, grid_y, grid_z], axis=-1)  # shape (G, G, G, 3)
    grid = grid[:, :, :, np.newaxis, :]  # (G, G, G, 1, 3)

    # Reshape anchors: (1, 1, 1, A, 3)
    anchor_tensor = norm_anchors.reshape((1, 1, 1, A, 3))

    # Decode predicted center and size
    # pred_centers = (bbox_preds[..., :3] * anchor_tensor + grid) / G  # V2 normalized center
    if mode == 'default':
        pred_centers = (bbox_preds[..., :3] + grid) / G  # V3  normalized center
    else: 
        pred_centers = bbox_preds[..., :3]  # V3  normalized center
        
    pred_sizes = bbox_preds[..., 3:] * anchor_tensor  # normalized sizes

    # Convert to real coordinates
    bboxes = []
    confidences = []

    for z in range(G):
        for y in range(G):
            for x in range(G):
                for a in range(A):
                    conf = conf_preds[z, y, x, a]
                    if conf > conf_thresh:
                        norm_cx, norm_cy, norm_cz = pred_centers[z, y, x, a]
                        norm_w, norm_h, norm_d = pred_sizes[z, y, x, a]

                        # Denormalize to real coordinates
                        cx = norm_cx * W
                        cy = norm_cy * H
                        cz = norm_cz * D
                        w = norm_w * W
                        h = norm_h * H
                        d = norm_d * D

                        bboxes.append((cz, cy, cx, d, h, w))  # z, y, x format
                        confidences.append(float(conf))

    return bboxes, confidences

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

def compute_iou_3d(box1, box2):
    """
    Compute the Intersection over Union (IoU) for two 3D bounding boxes.
    
    Args:
        box1, box2: Two bounding boxes in corner format (zmin, ymin, xmin, zmax, ymax, xmax).
        
    Returns:
        IoU: Intersection over Union value.
    """
    zmin1, ymin1, xmin1, zmax1, ymax1, xmax1 = box1
    zmin2, ymin2, xmin2, zmax2, ymax2, xmax2 = box2
    
    # Calculate the intersection boundaries
    zmin_inter = max(zmin1, zmin2)
    ymin_inter = max(ymin1, ymin2)
    xmin_inter = max(xmin1, xmin2)
    zmax_inter = min(zmax1, zmax2)
    ymax_inter = min(ymax1, ymax2)
    xmax_inter = min(xmax1, xmax2)
    
    # Calculate the intersection volume
    inter_depth = max(0, zmax_inter - zmin_inter)
    inter_height = max(0, ymax_inter - ymin_inter)
    inter_width = max(0, xmax_inter - xmin_inter)
    inter_volume = inter_depth * inter_height * inter_width
    
    # Calculate the volume of both bounding boxes
    vol1 = (zmax1 - zmin1) * (ymax1 - ymin1) * (xmax1 - xmin1)
    vol2 = (zmax2 - zmin2) * (ymax2 - ymin2) * (xmax2 - xmin2)
    
    # Calculate the union volume
    union_volume = vol1 + vol2 - inter_volume
    
    # Compute IoU
    iou = inter_volume / union_volume if union_volume != 0 else 0
    
    return iou


def compute_iou_matrix(bboxes):
    # Vectorized computation for all pairs of IoU values between bounding boxes
    num_boxes = len(bboxes)
    iou_matrix = np.zeros((num_boxes, num_boxes), dtype=np.float32)
    for i in range(num_boxes):
        for j in range(i + 1, num_boxes):
            iou_matrix[i, j] = compute_iou_3d(bboxes[i], bboxes[j])
            iou_matrix[j, i] = iou_matrix[i, j]  # Symmetric IoU matrix
    return iou_matrix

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

def nms_3d_optimized(bboxes, confidences, iou_threshold=0.5):
    # Convert to corner format once
    bboxes_corners = np.array([convert_center_to_corners(bbox) for bbox in bboxes])

    # Sort by confidence
    sorted_indices = np.argsort(confidences)[::-1]
    sorted_bboxes = bboxes_corners[sorted_indices]
    
    # Compute IoU matrix for sorted bounding boxes
    iou_matrix = compute_iou_matrix(sorted_bboxes)

    # Perform NMS using the IoU matrix
    selected_indices = []
    while len(sorted_indices) > 0:
        # Select the box with the highest confidence
        current_idx = sorted_indices[0]
        selected_indices.append(current_idx)

        # Remove boxes with IoU above the threshold
        overlap_indices = np.where(iou_matrix[current_idx] < iou_threshold)[0]
        sorted_indices = sorted_indices[overlap_indices]
    
    return selected_indices

def nms_3d(bboxes, confidences, iou_threshold=0.5):
    """
    Perform Non-Maximum Suppression (NMS) on 3D bounding boxes.
    
    Args:
        bboxes (list): List of bounding boxes in (center_z, center_y, center_x, depth, height, width) format.
        confidences (list): List of confidence scores for each bounding box.
        iou_threshold (float): IoU threshold for suppression.
        
    Returns:
        List of indices of bounding boxes to keep after NMS.
    """
    # Convert bounding boxes to corner format
    bboxes_corners = [convert_center_to_corners(bbox) for bbox in bboxes]
    
    # Sort the bounding boxes by confidence scores in descending order
    sorted_indices = np.argsort(confidences)[::-1]
    
    selected_indices = []
    
    while len(sorted_indices) > 0:
        # Select the box with the highest confidence
        current_idx = sorted_indices[0]
        selected_indices.append(current_idx)
        
        # Remove the current box from the list
        sorted_indices = sorted_indices[1:]
        
        # Filter out boxes that have a high IoU with the current box
        keep_indices = []
        for idx in sorted_indices:
            iou = compute_iou_3d(bboxes_corners[current_idx], bboxes_corners[idx])
            if iou < iou_threshold:
                keep_indices.append(idx)
        
        # Update the sorted indices with the boxes that passed the IoU threshold
        sorted_indices = np.array(keep_indices)
    
    return selected_indices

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

root_data = r'D:\Bleeding_DATA\withouthead'
for icase in range(6,7):
    # icase = 1
    root_output = r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\real_bleeding_experiments\anedet_anchor\anedet_anchor3'
    root_output = join(root_output, 'test'+str(icase))
    mode = 'default' # default - hybrid
    # aspp = [3, 6, 9]
    aspp =  False
    # root_output = r'D:\Repositories\yoloDet\data'
    voi_size = 96
    half_width = int(voi_size*0.5)# // 2
    grid_size = [12]
    anchors= np.array([(15,15,15), (35,35,35), (65,65,65)])
    norm_anchor = anchors/voi_size
    in_value_range =  [[0,160],[160,320],[320,480]]
    basic_thres = 0.7
    n_model = 'last' # best | last
    
    in_channel_num = n_ch = len(in_value_range)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model_anedet_Anchors(in_channel_num, len(anchors), aspp=aspp).to(device)
    model.load_state_dict(torch.load(join(root_output, n_model+"_model.pth")))
    model.eval()
    #load the test list name
    in_path_list = []
    with open(f'D:\Bleeding_DATA\split_withouthead\group_{icase}.txt', 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))
    
    
    multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
    for it, ids in enumerate(in_path_list):
    # for it in range(9,12):
        print(it)
        # it = 0; ids = in_path_list[it]
        org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        org_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
        org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'ori.mhd'))
        
        gt_masks, gt_radii = create_gt_masks_for_case(org_label)
        # org_mask = post_process_lung_mask(org_mask>0, structure_size=5)
        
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

