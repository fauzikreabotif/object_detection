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


def compute_metrics(pred_boxes, true_boxes, iou_threshold=0.1):
    """
    Compute precision, recall, and F1 score for 3D bounding boxes.
    
    Args:
        pred_boxes (numpy array): Predicted bounding boxes, shape (N, 6), format [xmin, ymin, zmin, xmax, ymax, zmax].
        true_boxes (numpy array): Ground truth bounding boxes, shape (M, 6), format [xmin, ymin, zmin, xmax, ymax, zmax].
        iou_threshold (float): Intersection-over-Union (IoU) threshold to determine a match.
        
    Returns:
        precision (float): Precision metric.
        recall (float): Recall metric.
        f1_score (float): F1 score.
    """
    TP, FP, FN = 0, 0, 0  # True Positives, False Positives, False Negatives
    matched_true_boxes = []  # Keep track of which true boxes are matched

    # Convert to lists of boxes for easier iteration
    pred_boxes = pred_boxes.tolist()
    true_boxes = true_boxes.tolist()

    # Loop through predicted boxes
    for pred_box in pred_boxes:
        matched = False
        # Loop through true boxes and compute IoU
        for true_box in true_boxes:
            if true_box in matched_true_boxes:
                continue  # Skip if this true box has already been matched

            # Compute 3D IoU
            iou = compute_iou_3d(pred_box, true_box)
            if iou >= iou_threshold:
                matched = True
                matched_true_boxes.append(true_box)  # Mark this true box as matched
                break

        if matched:
            TP += 1  # True Positive: the predicted box matched a ground truth box
        else:
            FP += 1  # False Positive: predicted box had no matching ground truth box

    # Any remaining true boxes that didn't have a match are False Negatives
    FN = len(true_boxes) - len(matched_true_boxes)  # Only unmatched true boxes are FN

    # Compute precision, recall, and F1 score
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"TP: {TP}, FP: {FP}, FN: {FN}")
    return precision, recall, f1_score

def compute_metrics2(pred_boxes, true_boxes):
    """
    Compute precision, recall, and F1 score for 3D bounding boxes.
    
    Args:
        pred_boxes (numpy array): Predicted bounding boxes, shape (N, 6), format [xmin, ymin, zmin, xmax, ymax, zmax].
        true_boxes (numpy array): Ground truth bounding boxes, shape (M, 6), format [xmin, ymin, zmin, xmax, ymax, zmax].
        
    Returns:
        precision (float): Precision metric.
        recall (float): Recall metric.
        f1_score (float): F1 score.
    """
    TP, FP, FN = 0, 0, 0  # True Positives, False Positives, False Negatives
    matched_true_boxes = []  # Keep track of matched ground truth boxes

    # Convert predicted boxes to their center coordinates
    pred_centers = np.array([
        [(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2]
        for box in pred_boxes
    ])

    # Loop through predicted centers
    for pred_center in pred_centers:
        matched = False
        # Check if the predicted center lies inside any ground truth bounding box
        for i, true_box in enumerate(true_boxes):
            if i in matched_true_boxes:
                continue  # Skip already matched ground truth

            xmin, ymin, zmin, xmax, ymax, zmax = true_box
            if (
                xmin <= pred_center[0] <= xmax and
                ymin <= pred_center[1] <= ymax and
                zmin <= pred_center[2] <= zmax
            ):
                matched = True
                matched_true_boxes.append(i)  # Mark this ground truth box as matched
                break

        if matched:
            TP += 1  # True Positive
        else:
            FP += 1  # False Positive

    # False Negatives: Any unmatched ground truth boxes
    FN = len(true_boxes) - len(matched_true_boxes)

    # Compute precision, recall, and F1 score
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"TP: {TP}, FP: {FP}, FN: {FN}")
    return precision, recall, f1_score

def compute_metrics_mask(pred_boxes, gt_masks, gt_radii):
    """
    Compute precision, recall, and F1 score for 3D predictions based on mask and radius criteria.
    
    Args:
        pred_boxes (numpy array): Predicted bounding boxes, shape (N, 6), format [xmin, ymin, zmin, xmax, ymax, zmax].
        gt_masks (list of numpy arrays): Ground truth masks for each label in the case. Each element is an array
                                          of shape (num_pixels, 3) representing the (z, y, x) positions.
        gt_radii (numpy array): Radii for each ground truth label. Array of shape (num_labels,).
        
    Returns:
        precision (float): Precision metric.
        recall (float): Recall metric.
        f1_score (float): F1 score.
    """
    TP, FP, FN = 0, 0, 0  # True Positives, False Positives, False Negatives
    matched_gt_indices = set()  # Keep track of matched ground truth masks

    # Convert predicted boxes to their center of gravity
    pred_centers = np.array([
        [(box[0] + box[3]) / 2, (box[1] + box[4]) / 2, (box[2] + box[5]) / 2]
        for box in pred_boxes
    ])

    # Loop through predicted centers
    for pred_center in pred_centers:
        matched = False
        # Loop through each ground truth mask and radius
        for idx, (gt_mask, gt_radius) in enumerate(zip(gt_masks, gt_radii)):
            if idx in matched_gt_indices:
                continue  # Skip if this ground truth is already matched

            # Compute the distance between the predicted center and the ground truth center of gravity
            gt_center = gt_mask.mean(axis=0)
            distance = np.linalg.norm(pred_center - gt_center)

            # Check if the predicted center satisfies the conditions
            if (
                any(np.array_equal(pred_center, pixel) for pixel in gt_mask) and
                distance <= gt_radius
            ):
                matched = True
                matched_gt_indices.add(idx)  # Mark this ground truth as matched
                break

        if matched:
            TP += 1  # True Positive
        else:
            FP += 1  # False Positive

    # False Negatives: Any unmatched ground truth masks
    FN = len(gt_masks) - len(matched_gt_indices)

    # Compute precision, recall, and F1 score
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"TP: {TP}, FP: {FP}, FN: {FN}")
    return precision, recall, f1_score

def froc_curve_multiple(bboxes_list, confidences_list, gt_bboxes_list, iou_threshold=0.5):
    """
    Calculate the FROC curve from multiple datasets for 3D object detection.
    
    Args:
        bboxes_list (list of numpy arrays): List of predicted bounding boxes for each dataset.
                                            Each array is of size (unknown, 6) for 3D bounding boxes.
        confidences_list (list of numpy arrays): List of confidence scores for each dataset.
                                                 Each array is of size (unknown,) corresponding to bboxes_list.
        gt_bboxes_list (list of numpy arrays): List of ground truth bounding boxes for each dataset.
                                               Each array is of size (num_of_labels, 6).
        iou_threshold (float): IoU threshold to consider a prediction as a true positive.
        
    Returns:
        tuple: (FROC thresholds, sensitivity, false positive rate).
    """
    all_tp = []
    all_fp = []
    all_froc_thresholds = []
    num_gt_total = 0
    num_images = len(bboxes_list)  # Number of datasets
    
    for bboxes, confidences, gt_bboxes in zip(bboxes_list, confidences_list, gt_bboxes_list): # calculate per case
        # Sort predictions by confidence score (descending order)
        sorted_indices = confidences.argsort()[::-1]
        bboxes = bboxes[sorted_indices]
        confidences = confidences[sorted_indices]
        
        num_gt = gt_bboxes.shape[0]
        num_pred = bboxes.shape[0]
        num_gt_total += num_gt

        # Initialize true positive and false positive counters for this dataset
        tp = np.zeros(num_pred)
        fp = np.zeros(num_pred)
        matched_gt = np.zeros(num_gt)

        # Iterate through the predictions for the current dataset
        for i, pred_bbox in enumerate(bboxes):
            pred_box = pred_bbox[:6]

            # Compute IoU with all ground truth bounding boxes for this dataset
            ious = np.array([compute_iou_3d(pred_box, gt_box) for gt_box in gt_bboxes])
            best_iou_idx = np.argmax(ious)
            best_iou = ious[best_iou_idx]

            if best_iou >= iou_threshold and matched_gt[best_iou_idx] == 0:
                tp[i] = 1
                matched_gt[best_iou_idx] = 1  # Mark this ground truth as matched
            else:
                fp[i] = 1

        # Accumulate true positives, false positives, and confidence thresholds for all datasets
        all_tp.append(tp)
        all_fp.append(fp)
        all_froc_thresholds.append(confidences)

    # Concatenate results across all datasets
    all_tp = np.concatenate(all_tp)
    all_fp = np.concatenate(all_fp)
    all_froc_thresholds = np.concatenate(all_froc_thresholds)

    # Sort the concatenated predictions by their confidence thresholds
    sorted_indices = np.argsort(-all_froc_thresholds)
    all_tp = all_tp[sorted_indices]
    all_fp = all_fp[sorted_indices]
    all_froc_thresholds = all_froc_thresholds[sorted_indices]

    # Calculate cumulative true positives and false positives
    tp_cumsum = np.cumsum(all_tp)
    fp_cumsum = np.cumsum(all_fp)

    # Sensitivity: True Positives / Ground Truth Positives (across all datasets)
    sensitivity = tp_cumsum / num_gt_total

    # False Positive Rate: False Positives per image (use total number of images)
    false_positive_rate = fp_cumsum / num_images

    return all_froc_thresholds, sensitivity, false_positive_rate

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def downsample_mask_and_bboxes(labeled_mask, bounding_boxes, downsample_factor=2):
    """
    Downsample a 3D labeled mask and adjust the bounding boxes accordingly.
    
    Args:
        labeled_mask (np.ndarray): The 3D mask to be downsampled.
        bounding_boxes (list): List of bounding boxes in (center_z, center_y, center_x, depth, height, width) format.
        downsample_factor (int): The factor by which to downsample the mask.
        
    Returns:
        np.ndarray: The downsampled mask.
        list: Adjusted bounding boxes based on the downsampled mask.
    """
    # Downsample the mask by taking every nth element in each dimension
    mask_downsampled = labeled_mask[::downsample_factor, ::downsample_factor, ::downsample_factor]
    
    # Adjust bounding boxes to account for downsampling
    adjusted_bboxes = []
    for bbox in bounding_boxes:
        center_z, center_y, center_x, depth, height, width = bbox

        # Scale the center and dimensions by the downsampling factor
        adjusted_center_z = center_z / downsample_factor
        adjusted_center_y = center_y / downsample_factor
        adjusted_center_x = center_x / downsample_factor

        adjusted_depth = depth / downsample_factor
        adjusted_height = height / downsample_factor
        adjusted_width = width / downsample_factor

        adjusted_bboxes.append((
            adjusted_center_z, adjusted_center_y, adjusted_center_x,
            adjusted_depth, adjusted_height, adjusted_width
        ))

    return mask_downsampled, adjusted_bboxes

from mayavi import mlab

def visualize_mask_and_bboxes(original_image, mask_image, bounding_boxes, xyz = False):
    """
    Visualize 3D mask, bounding boxes, and a single slice (axial, sagittal, or coronal) 
    from the original image.
    
    Args:
        original_image (numpy array): 3D original image.
        mask_image (numpy array): 3D binary mask where non-zero values represent the region of interest.
        bounding_boxes (list of tuples): List of bounding boxes, where each box is defined by
                                         (xmin, ymin, zmin, xmax, ymax, zmax).
    """
    CTs = (original_image*255).astype(np.uint8)
    # Step 1: Visualize the 3D mask
    mlab.figure(bgcolor=(1, 1, 1))  # Set background to white for better visibility
    mlab.contour3d(mask_image.astype(np.uint8), contours=[0.5], color=(0, 0, 1), opacity=0.3)  # Blue mask

    # Step 2: Visualize the bounding boxes
    for bbox in bounding_boxes:
        xmin, ymin, zmin, xmax, ymax, zmax = bbox

        # Get the corners of the bounding box
        corners = np.array([
            [xmin, ymin, zmin], [xmin, ymax, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin],
            [xmin, ymin, zmax], [xmin, ymax, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax]
        ])

        # Define the edges between the corners
        edges = [
            (0, 1), (1, 3), (3, 2), (2, 0),  # Bottom square
            (4, 5), (5, 7), (7, 6), (6, 4),  # Top square
            (0, 4), (1, 5), (2, 6), (3, 7)   # Side edges
        ]

        # Draw the edges of the bounding box
        for edge in edges:
            start, end = corners[edge[0]], corners[edge[1]]
            mlab.plot3d([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], color=(1, 0, 0), tube_radius=0.5)

    x,y,z = CTs.shape
    if xyz == True :
        mlab.volume_slice(CTs, plane_orientation='x_axes', slice_index=round(x/2), colormap='gray')
        mlab.volume_slice(CTs, plane_orientation='y_axes', slice_index=round(y/2), colormap='gray')
        mlab.volume_slice(CTs, plane_orientation='z_axes', slice_index=round(z/2), colormap='gray')
    # Position the scan upright, 
    # so the head of the patient would be at the top facing the camera
    
    mlab.zlabel('Z'); mlab.xlabel('X'); mlab.ylabel('Y')
    
def visualize_mask_and_bboxes_without_original(mask, bounding_boxes):
    """
    Visualize 3D mask and bounding boxes using Mayavi.
    
    Args:
        mask (numpy array): 3D binary mask where non-zero values represent the region of interest.
        bounding_boxes (list of tuples): List of bounding boxes, where each box is defined by 
                                         (xmin, ymin, zmin, xmax, ymax, zmax).
    """
    # Step 1: Visualize the 3D mask
    mlab.figure(bgcolor=(1, 1, 1))  # Set background to white for better visibility
    mlab.contour3d(mask.astype(np.uint8), contours=[0.5], color=(0, 0, 1), opacity=0.3)  # Blue mask

    # Step 2: Visualize the bounding boxes
    for bbox in bounding_boxes:
        xmin, ymin, zmin, xmax, ymax, zmax = bbox

        # Get the corners of the bounding box
        corners = np.array([
            [xmin, ymin, zmin], [xmin, ymax, zmin], [xmax, ymin, zmin], [xmax, ymax, zmin],
            [xmin, ymin, zmax], [xmin, ymax, zmax], [xmax, ymin, zmax], [xmax, ymax, zmax]
        ])

        # Define the edges between the corners
        edges = [
            (0, 1), (1, 3), (3, 2), (2, 0),  # Bottom square
            (4, 5), (5, 7), (7, 6), (6, 4),  # Top square
            (0, 4), (1, 5), (2, 6), (3, 7)   # Side edges
        ]

        # Draw the edges of the bounding box
        for edge in edges:
            start, end = corners[edge[0]], corners[edge[1]]
            mlab.plot3d([start[0], end[0]], [start[1], end[1]], [start[2], end[2]], color=(1, 0, 0), tube_radius=0.5)

    # Show the figure
    mlab.show()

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
 
def froc_curve_custom(bboxes_list, confidences_list, gt_mask_list, radii_list):
    """
    Calculate the FROC curve based on center-of-gravity criteria with pixel locations for ground truth regions.

    Args:
        bboxes_list (list of numpy arrays): List of predicted bounding boxes for each dataset.
                                            Each array is of size (unknown, 6) for 3D bounding boxes.
        confidences_list (list of numpy arrays): List of confidence scores for each dataset.
                                                 Each array is of size (unknown,) corresponding to bboxes_list.
        gt_mask_list (list of numpy arrays): List of ground truth pixel positions for each dataset.
                                             Each array is of shape (num_of_labels, num_pixels, 3) 
                                             where each entry is [z, y, x].
        radii_list (list of numpy arrays): List of radii for each ground truth region.

    Returns:
        tuple: (FROC thresholds, sensitivity, false positive rate).
    """
    def compute_center_of_gravity(mask):
        """Calculate the center of gravity (COG) for a set of 3D pixel positions."""
        return mask.mean(axis=0)

    def compute_distance(cog1, cog2):
        """Compute Euclidean distance between two centers of gravity."""
        return np.sqrt(np.sum((cog1 - cog2) ** 2))

    all_tp = []
    all_fp = []
    all_froc_thresholds = []
    num_gt_total = 0
    num_images = len(bboxes_list)  # Number of datasets

    for bboxes, confidences, gt_masks, radii in zip(bboxes_list, confidences_list, gt_mask_list, radii_list):
        # Sort predictions by confidence score (descending order)
        sorted_indices = confidences.argsort()[::-1]
        bboxes = bboxes[sorted_indices]
        confidences = confidences[sorted_indices]

        num_gt = len(gt_masks)
        num_pred = bboxes.shape[0]
        num_gt_total += num_gt

        # Compute the center of gravity for each ground truth mask
        gt_cogs = np.array([compute_center_of_gravity(mask) for mask in gt_masks])

        # Initialize true positive and false positive counters for this dataset
        tp = np.zeros(num_pred)
        fp = np.zeros(num_pred)
        matched_gt = np.zeros(num_gt)

        # Iterate through the predictions for the current dataset
        for i, pred_bbox in enumerate(bboxes):
            # Calculate center of gravity for the predicted bounding box
            pred_cog = [(pred_bbox[0] + pred_bbox[3]) / 2,
                        (pred_bbox[1] + pred_bbox[4]) / 2,
                        (pred_bbox[2] + pred_bbox[5]) / 2]

            # Check against all GT masks
            for gt_idx, (gt_cog, radius) in enumerate(zip(gt_cogs, radii)):
                # TP Criterion 1: Predicted COG is within the GT mask
                pred_cog = np.array(pred_cog)
                is_within_region = any(
                    np.array_equal(pred_cog.round(), pixel) for pixel in gt_masks[gt_idx]
                )
                # TP Criterion 2: Distance between predicted COG and GT COG is within the radius
                is_within_radius = compute_distance(pred_cog, gt_cog) <= radius

                if (is_within_region or is_within_radius) and matched_gt[gt_idx] == 0:
                    tp[i] = 1
                    matched_gt[gt_idx] = 1  # Mark this ground truth as matched
                    break
            else:
                fp[i] = 1

        # Accumulate true positives, false positives, and confidence thresholds for all datasets
        all_tp.append(tp)
        all_fp.append(fp)
        all_froc_thresholds.append(confidences)

    # Concatenate results across all datasets
    all_tp = np.concatenate(all_tp)
    all_fp = np.concatenate(all_fp)
    all_froc_thresholds = np.concatenate(all_froc_thresholds)

    # Sort the concatenated predictions by their confidence thresholds
    sorted_indices = np.argsort(-all_froc_thresholds)
    all_tp = all_tp[sorted_indices]
    all_fp = all_fp[sorted_indices]
    all_froc_thresholds = all_froc_thresholds[sorted_indices]

    # Calculate cumulative true positives and false positives
    tp_cumsum = np.cumsum(all_tp)
    fp_cumsum = np.cumsum(all_fp)

    # Sensitivity: True Positives / Ground Truth Positives (across all datasets)
    sensitivity = tp_cumsum / num_gt_total

    # False Positive Rate: False Positives per image (use total number of images)
    false_positive_rate = fp_cumsum / num_images

    return all_froc_thresholds, sensitivity, false_positive_rate

def froc_curve_custom_gpu(bboxes_list, confidences_list, gt_mask_list, radii_list):
    """
    GPU-accelerated version of the FROC curve calculation based on center-of-gravity criteria.

    Args:
        bboxes_list (list of numpy arrays): Predicted bounding boxes for each dataset (unknown, 6).
        confidences_list (list of numpy arrays): Confidence scores for predictions (unknown,).
        gt_mask_list (list of numpy arrays): Ground truth pixel positions (num_of_labels, num_pixels, 3).
        radii_list (list of numpy arrays): Radii for each ground truth region.

    Returns:
        tuple: (FROC thresholds, sensitivity, false positive rate).
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def compute_center_of_gravity(mask):
        """Calculate the center of gravity (COG) for a set of 3D pixel positions."""
        return mask.to(torch.float32).mean(dim=0)

    all_tp, all_fp, all_froc_thresholds = [], [], []
    num_gt_total, num_images = 0, len(bboxes_list)

    for bboxes, confidences, gt_masks, radii in zip(bboxes_list, confidences_list, gt_mask_list, radii_list):
        # Move data to GPU
        bboxes = torch.tensor(bboxes, device=device)
        confidences = torch.tensor(confidences, device=device)
        gt_masks = [torch.tensor(mask, device=device) for mask in gt_masks]
        radii = torch.tensor(radii, device=device)

        # Sort predictions by confidence score
        sorted_indices = torch.argsort(confidences, descending=True)
        bboxes = bboxes[sorted_indices]
        confidences = confidences[sorted_indices]

        num_gt = len(gt_masks)
        num_pred = bboxes.shape[0]
        num_gt_total += num_gt

        # Compute the center of gravity for each ground truth mask
        gt_cogs = torch.stack([compute_center_of_gravity(mask) for mask in gt_masks])

        tp = torch.zeros(num_pred, device=device)
        fp = torch.zeros(num_pred, device=device)
        matched_gt = torch.zeros(num_gt, device=device)

        # Iterate through the predictions
        for i, pred_bbox in enumerate(bboxes):
            pred_cog = torch.tensor([(pred_bbox[0] + pred_bbox[3]) / 2,
                                     (pred_bbox[1] + pred_bbox[4]) / 2,
                                     (pred_bbox[2] + pred_bbox[5]) / 2], device=device)

            for gt_idx, (gt_cog, radius) in enumerate(zip(gt_cogs, radii)):
                if matched_gt[gt_idx] == 0:
                    is_within_region = torch.any(
                            torch.all(torch.isclose(pred_cog.round(), gt_masks[gt_idx].to(pred_cog.dtype), atol=1e-1), dim=1)
                        )
                    is_within_radius = torch.norm(pred_cog - gt_cog) <= radius

                    if is_within_region or is_within_radius:
                        tp[i] = 1
                        matched_gt[gt_idx] = 1
                        break
            else:
                fp[i] = 1

        all_tp.append(tp)
        all_fp.append(fp)
        all_froc_thresholds.append(confidences)

    # Concatenate results
    all_tp = torch.cat(all_tp)
    all_fp = torch.cat(all_fp)
    all_froc_thresholds = torch.cat(all_froc_thresholds)

    # Sort by confidence
    sorted_indices = torch.argsort(-all_froc_thresholds)
    all_tp = all_tp[sorted_indices]
    all_fp = all_fp[sorted_indices]
    all_froc_thresholds = all_froc_thresholds[sorted_indices]

    # Compute cumulative sums
    tp_cumsum = torch.cumsum(all_tp, dim=0)
    fp_cumsum = torch.cumsum(all_fp, dim=0)

    # Sensitivity and false positive rate
    sensitivity = tp_cumsum.cpu().numpy() / num_gt_total
    false_positive_rate = fp_cumsum.cpu().numpy() / num_images

    return all_froc_thresholds.cpu().numpy(), sensitivity, false_positive_rate

os.chdir(r'D:\Repositories\yoloDet')
# os.chdir('/mnt/d/Repositories/yoloDet')
import model_scratch
import  model_multiscales, model_multiscales2
import model_transformer
import model_scratch_ch_attention
import data_augmentation

root_data = r'D:\Bleeding_DATA\withouthead'
for icase in range(1, 2):
    root_output = r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\real_bleeding_experiments\anedet_e200\test'+str(icase)
    # root_output = r'D:\Repositories\yoloDet\data'
    voi_size = 96
    half_width = int(voi_size*0.5)# // 2
    grid_size = [12]
    # grid_size  = [3, 6, 12]
    # grid_size  = [12, 6, 3] #mutiscales2-retinanet
    in_value_range =  [[0,160],[160,320],[320,480]]
    # in_value_range =  [[-50,500]]
    # in_value_range =  [[50,350]]
    basic_thres = 0.95
    n_model = 'last'
    
    in_channel_num = n_ch = len(in_value_range)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model_scratch.Model(in_channel_num).to(device)
    # model = model_transformer.Model(in_channel_num).to(device)
    # model = model_multiscales.Model_deepest(in_channel_num).to(device)
    # model = model_multiscales2.RetinaNet3DAnchorFree(num_channels=in_channel_num).to(device)
    # model = model_scratch_ch_attention.Model(in_channel_num).to(device)
    # model = model_multiscales.Model(in_channel_num).to(device)
    model.load_state_dict(torch.load(join(root_output, n_model+"_model.pth")))
    model.eval()
    
    # '''  predict on the npz trainimg'''
    # root_npz = r'D:\tmp\lung_cad_npz_data'
    # data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
    # data_tmp = data_tmp[:,np.newaxis,...]
    # gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
    # gt_tmp = gt_tmp[:,np.newaxis,...]
    
    # data_tmp, gt_tmp = data_augmentation.get_data(data_tmp,
    #                                 gt_tmp,
    #                                 voi_size = voi_size,
    #                                 augmentation_num = 0,
    #                                 shuffle=False)
    # dimentions = []
    # for ik  in range(200):
    #     # ik = 3
    #     real_bbx, labels = extract_real_center_from_mask(gt_tmp[ik][0]) # extract real box
    #     normalized_center = [normalize_bounding_box_center(bbox, (96,96,96)) for bbox in real_bbx]
    #     gt_grid_pos,  gt_grid_cla= center_create_3d_grid_gt_separate(normalized_center, grid_size=12)
    
    #     with torch.no_grad():
    #         patch = torch.from_numpy(data_tmp[ik])
    #         classification_output, position_output  = model(patch.unsqueeze(0).to(device,dtype=torch.float))
            
            
    #         classification_output = classification_output[0][0].cpu().numpy()
    #         position_output = position_output[0][0].cpu().numpy()
            
    #         # classification_output = torch.sigmoid(classification_output[0][0]).cpu().numpy()
    #         # center = torch.sigmoid(position_output[0][0][..., :3]).cpu().numpy()
    #         # dims = torch.exp(position_output[0][0][..., 3:]).cpu().numpy()
    #         # # # Concatenate center and dims along the last axis to get shape (12, 12, 12, 6)
    #         # position_output = np.concatenate((center, dims), axis=-1)
            
    #     real_bbx_2, gt_class2 = reverse_3d_grid_to_real_bboxes(gt_grid_pos, gt_grid_cla, grid_size=12, mask_shape=(96, 96, 96))
    #     real_bbx_hasil, confi_hasil = reverse_3d_grid_to_real_bboxes(position_output, classification_output, grid_size=12, mask_shape=(96, 96, 96))
    #     real_bbx_hasil = np.array(real_bbx_hasil)[np.array(confi_hasil)>basic_thres]
    #     confi_hasil  = np.array(confi_hasil)[np.array(confi_hasil)>basic_thres]
        
    #     keep = nms_3d(list(real_bbx_hasil), list(confi_hasil), iou_threshold=0.1)
    #     confi_hasil = confi_hasil[keep]
    #     real_bbx_hasil = real_bbx_hasil[keep]
        
    #     real_bbx_hasil_corner = [convert_center_to_corners(bbx) for bbx in real_bbx_hasil]
    #     gt_bbx_corner = [convert_center_to_corners(bbx) for bbx in real_bbx]
        
    #     compute_metrics(real_bbx_hasil_corner, gt_bbx_corner, iou_threshold=0.1)
        
    #     visualize_mask_and_bboxes(gt_tmp[ik][0]>0, real_bbx_hasil_corner)
    
    
    #load the test list name
    in_path_list = []
    with open(f'D:\Bleeding_DATA\split_withouthead\group_{icase}.txt', 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))
    
    
    multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
    for it, ids in enumerate(in_path_list):
    # for it in range(9,12):
        print(it)
        # it = 10; ids = in_path_list[it]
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
        test_data = np.zeros([total_voi_num, n_ch, voi_size, voi_size, voi_size]).astype(np.float16)
        start_pos_s = np.zeros([total_voi_num, 3], dtype=np.uint16)
        voi_cnt = 0
    
        for k in range(voi_num[0]):
            z_start = extract_org[0] + half_width * k
            for j in range(voi_num[1]):
                y_start = extract_org[1] + half_width * j
                for i in range(voi_num[2]):
                    x_start = extract_org[2] + half_width * i
    
                    test_data[voi_cnt] = normalized_volume[:,
                                         z_start:z_start + voi_size,
                                         y_start:y_start + voi_size,
                                         x_start:x_start + voi_size]
                    
                    start_pos_s[voi_cnt] = [z_start, y_start, x_start]
    
                    voi_cnt += 1
        ##################################
        del normalized_volume
        test_data = torch.from_numpy(test_data)
        
        # Initialize as empty numpy arrays
        bounding_boxes = np.empty((0, 6), dtype=np.float32)  # Shape (unknown, 6) initially
        classifications = np.empty((0,), dtype=np.float32)   # Shape (unknown,)
        
        for iv, (istart, patch) in enumerate(zip(start_pos_s, test_data)):
            # iv = 29; patch = test_data[iv]; istart = start_pos_s[iv]
            classification_outputs=[]; position_outputs=[]; 
            with torch.no_grad():
                classification_output, position_output = model(patch.unsqueeze(0).to(device, dtype=torch.float))
                for gi in range(len(grid_size)):
                    classification_outputs.append(classification_output[gi][0].cpu().numpy())
                    position_outputs.append(position_output[gi][0].cpu().numpy())
    
            # Get real bounding boxes and confidences
            real_bbx_hasil = []; confi_hasil = []
            for i_s, iscale in enumerate(grid_size):
                # i_s = 2; iscale = grid_size[i_s]
                if not np.max(classification_outputs[i_s])>basic_thres:
                    continue
                real_bbx_hasi, confi_hasi = reverse_3d_grid_to_real_bboxes(
                    position_outputs[i_s], classification_outputs[i_s], grid_size=iscale, mask_shape=(96, 96, 96)
                )
                real_bbx_hasil+=real_bbx_hasi; confi_hasil+=confi_hasi
            
            if len(confi_hasil) == 0:
                continue
            
            # Convert to numpy arrays and filter by confidence > 0.5
            real_bbx_hasil = np.array(real_bbx_hasil)[np.array(confi_hasil) > basic_thres]
            confi_hasil = np.array(confi_hasil)[np.array(confi_hasil) > basic_thres]
            
            real_bbx_hasil[:,:3] = real_bbx_hasil[:,:3]+istart# add with the start potition to get the potition in original input 
            # Concatenate the results to the existing arrays
            bounding_boxes = np.concatenate([bounding_boxes, real_bbx_hasil], axis=0)
            classifications = np.concatenate([classifications, confi_hasil], axis=0)
        
        # keep2 = nms_3d(list(bounding_boxes), list(classifications), iou_threshold=0.1)
        # keep = nms_3d_optimized(list(bounding_boxes), list(classifications), iou_threshold=0.1)
        bounding_boxes_gpu = torch.tensor(bounding_boxes, dtype=torch.float32).cuda()
        classifications_gpu = torch.tensor(classifications, dtype=torch.float32).cuda()
        keep = nms_3d_optimized_GPU(bounding_boxes_gpu, classifications_gpu, iou_threshold=0.1)
        keep = keep.cpu().numpy()
        
        print(f'candidates: {len(keep)}/{len(classifications)}')
        
        classifications = classifications[keep]
        bounding_boxes = bounding_boxes[keep]
        #eliminate outside lung area 
        # ss = np.array([i for i, bbi in  enumerate(bounding_boxes) if org_mask[int(bbi[0]), int(bbi[1]), int(bbi[2])] == 1])
        ss = []
        for ik, bbi in  enumerate(bounding_boxes):
            zz = z-1 if int(bbi[0])>z-1 else int(bbi[0])
            xx = x-1 if int(bbi[1])>x-1 else int(bbi[1])
            yy = y-1 if int(bbi[2])>y-1 else int(bbi[2])
            if org_mask[zz, xx, yy] == 1:
                ss.append(ik)
        ss = np.array(ss)
        
        
        classifications = classifications[ss]
        bounding_boxes = bounding_boxes[ss]
        
        
        bounding_boxes_corner = np.array([convert_center_to_corners(bbox) for bbox in bounding_boxes])
        gt_bbx_corner = np.array([convert_center_to_corners(bbox) for bbox in gt_bbx])
        
        _,_,_= compute_metrics(bounding_boxes_corner, gt_bbx_corner, iou_threshold=0.1)
    
        
        # mask, gbbx = downsample_mask_and_bboxes(org_label, bounding_boxes_corner, downsample_factor=2)
        # ori_im, _ = downsample_mask_and_bboxes(normalized_volume[0], gt_bbx_corner, downsample_factor=2)
        # visualize_mask_and_bboxes(ori_im, mask>0, gbbx, xyz=True)
        # compute_iou_3d(gt_bbx_corner[0], bounding_boxes_corner[1])
        
        multi_classifications.append(classifications)
        multi_bboxes.append(bounding_boxes_corner)
        multi_gt_bboxes.append(gt_bbx_corner)
        
        
        times.append(time.time()-t)
    np.savez(join(root_output, n_model+'_test.npz'), confidences = multi_classifications, bbox = multi_bboxes, gt = multi_gt_bboxes, time = times)
    
    all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_multiple(multi_bboxes, multi_classifications, multi_gt_bboxes, iou_threshold=0.1)    
        
        
    plt.figure(figsize=(8, 6))
    
    # Plot the FROC curve: Sensitivity vs False Positive Rate
    # plt.plot(false_positive_rate_, sensitivity_,  linestyle='-', color='r', label='FROC Curve')
    plt.plot(false_positive_rate, sensitivity,  linestyle='-', color='b', label='FROC Curve')
    # Label the axes
    plt.xlabel('False Positives per Case', fontsize=12)
    plt.ylabel('Sensitivity (True Positive Rate)', fontsize=12)
    plt.title('FROC Curve', fontsize=14)
    
    # plt.ylim(0,1)
    plt.yticks(np.arange(0, 1, 0.1))
    # plt.xlim(0,100)
    # plt.xticks(np.arange(0, 25, 5))
    # Display grid and legend
    plt.grid(True)
    plt.legend(['only on lung - modlR'])
    plt.show()
    
    
    
# cc = np.load(r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\new_label_data\n_postitive_c05p5_sgd_aug4_e100_5075\test_arealung_dilfill.npz', allow_pickle = True)
# multi_classifications_ = cc['confidences']   ;  multi_bboxes_ = cc['bbox'] ; multi_gt_bboxes_ = cc['gt']
 
# all_froc_thresholds_, sensitivity_, false_positive_rate_ = froc_curve_multiple(multi_bboxes_, multi_classifications_, multi_gt_bboxes_, iou_threshold=0.1)    
       

# plt.figure(figsize=(8, 6))

# # Plot the FROC curve: Sensitivity vs False Positive Rate
# plt.plot(false_positive_rate_[:1500], sensitivity_[:1500],  linestyle='-', color='r', label='FROC Curve')
# plt.plot(false_positive_rate[:1500], sensitivity[:1500],  linestyle='-', color='b', label='FROC Curve')
# # Label the axes
# plt.xlabel('False Positives per Case', fontsize=12)
# plt.ylabel('Sensitivity (True Positive Rate)', fontsize=12)
# plt.title('FROC Curve', fontsize=14)

# # plt.ylim(0,1)
# plt.yticks(np.arange(0, 1, 0.1))
# # plt.xlim(0,100)
# # plt.xticks(np.arange(0, 25, 5))
# # Display grid and legend
# plt.grid(True)
# plt.legend(['positive', 'mix'])
# plt.show()   
    
    
    
    
    
    
    












