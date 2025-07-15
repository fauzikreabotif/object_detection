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

def decode_grid_anchor_to_normalized_bboxes(position_gt_tensor, classification_gt, grid_size = 12, anchors = [(1,1,1)]):
    """
    Decode the ground truth position tensor to normalized bounding boxes.

    Args:
        position_gt_tensor: Tensor of shape [grid, grid, grid, num_anchors, 6]
                            containing the anchor offsets and dimensions.
        anchors: List of anchor sizes (e.g., [(w1, h1, d1), (w2, h2, d2)]).
        grid_size: Size of the grid for decoding (e.g., 12 for 12x12x12).

    Returns:
        normalized_bboxes: List of bounding boxes in normalized coordinates,
                           each in the format [normalized centers and dimentions].
    """
    normalized_bboxes = []
    classifications = []

    # Iterate over the grid
    for grid_x in range(grid_size):
        for grid_y in range(grid_size):
            for grid_z in range(grid_size):
                for anchor_idx in range(len(anchors)):
                    # Extract the position data for the current grid cell and anchor
                    pos_data = position_gt_tensor[grid_x, grid_y, grid_z, anchor_idx]
                    tx, ty, tz, tw, th, td = pos_data
                    
                    # If classification is 1 (object present), decode the bounding box
                    if classification_gt[grid_x, grid_y, grid_z, anchor_idx] >0:
                        # Compute the center coordinates in normalized space
                        center_x = (grid_x + tx) / grid_size
                        center_y = (grid_y + ty) / grid_size
                        center_z = (grid_z + tz) / grid_size
                        
                        # Compute the dimensions of the bounding box
                        anchor = anchors[anchor_idx]
                        width = max(0, np.exp(tw) * anchor[0])
                        height = max(0, np.exp(th) * anchor[1])
                        depth = max(0, np.exp(td) * anchor[2])

                        # Append the bounding box to the list
                        normalized_bboxes.append([center_x, center_y, center_z, width, height, depth])
                        classifications.append(classification_gt[grid_x, grid_y, grid_z, anchor_idx])

    return normalized_bboxes,classifications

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

os.chdir(r'D:\Repositories\yoloDet')
# os.chdir('/mnt/d/Repositories/yoloDet')
import osavYolov3
import data_augmentation

root_data = r'D:\tmp\lung_cad_npz_data\LungCT_1mm_180913'
root_output = r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\new_label_data\osav_nonAnchor_postitive_c05p5_sgd_aug4_e100_5075'
# root_output = r'D:\Repositories\yoloDet\data'
voi_size = 96
half_width = int(voi_size*0.5)# // 2
grid_size = 24
in_value_range = [[-1000,0]]
basic_thres = 0.9
# anchors = [(5,5,5), (10,10,10), (20,20,20)]
anchors = False
num_anchor = len(anchors) if anchors else False

in_channel_num = n_ch = len(in_value_range)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model= osavYolov3.get_model(num_anchor = num_anchor).to(device)
model.load_state_dict(torch.load(join(root_output, "best_model.pth")))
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
    
    normalized_volume = np.empty([0, z, x, y])
    for nch in range(n_ch):#we add a function for multi-channel input. 
        tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch])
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
    test_data = np.zeros([total_voi_num, n_ch, voi_size, voi_size, voi_size])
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
    
    test_data = torch.from_numpy(test_data)
    
    # Initialize as empty numpy arrays
    bounding_boxes = np.empty((0, 6), dtype=np.float32)  # Shape (unknown, 6) initially
    classifications = np.empty((0,), dtype=np.float32)   # Shape (unknown,)
    
    for iv, (istart, patch) in enumerate(zip(start_pos_s, test_data)):
        # iv = 29; patch = test_data[iv]; istart = start_pos_s[iv]
        with torch.no_grad():
            classification_output, position_output = model(patch.unsqueeze(0).to(device, dtype=torch.float), mode = 'test')
            classification_output = classification_output.unsqueeze(-1)
            classification_output = classification_output[0].cpu().numpy()
            position_output = position_output[0].cpu().numpy()
    
        
        # Only proceed if any classification exceeds the threshold
        if np.max(classification_output) <= basic_thres:
            continue
        # print(iv)
        if anchors:
            norm_bbx_hasil, confi_hasil = decode_grid_anchor_to_normalized_bboxes(position_output, classification_output[...,0], grid_size=grid_size, 
            anchors = anchors)
            #filter by confidence > 0.5
            norm_bbx_hasil = np.array(norm_bbx_hasil)[np.array(confi_hasil) > basic_thres]
            confi_hasil = np.array(confi_hasil)[np.array(confi_hasil) > basic_thres]
            
            real_bbx_hasil = np.array([denormalize_bounding_box_center(i, (voi_size,voi_size,voi_size)) for i in norm_bbx_hasil])
        else:
            # Get real bounding boxes and confidences
            real_bbx_hasil, confi_hasil = reverse_3d_grid_to_real_bboxes(
                position_output, classification_output, grid_size=grid_size, mask_shape=(voi_size, voi_size, voi_size)
            )
            real_bbx_hasil = np.array(real_bbx_hasil)[np.array(confi_hasil) > basic_thres]
            confi_hasil = np.array(confi_hasil)[np.array(confi_hasil) > basic_thres]
            
        # Convert to numpy arrays and 
        real_bbx_hasil[:,:3] = real_bbx_hasil[:,:3]+istart# add with the start potition to get the potition in original input 
        # Concatenate the results to the existing arrays
        bounding_boxes = np.concatenate([bounding_boxes, real_bbx_hasil], axis=0)
        classifications = np.concatenate([classifications, confi_hasil], axis=0)
    
    keep = nms_3d(list(bounding_boxes), list(classifications), iou_threshold=0.1)
    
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
    
    _,_,_=compute_metrics(bounding_boxes_corner, gt_bbx_corner, iou_threshold=0.1)
    
    # mask, gbbx = downsample_mask_and_bboxes(org_label, bounding_boxes_corner, downsample_factor=2)
    # ori_im, _ = downsample_mask_and_bboxes(normalized_volume[0], gt_bbx_corner, downsample_factor=2)
    # visualize_mask_and_bboxes(ori_im, mask>0, gbbx, xyz=True)
    # compute_iou_3d(gt_bbx_corner[0], bounding_boxes_corner[1])
    
    multi_classifications.append(classifications)
    multi_bboxes.append(bounding_boxes_corner)
    multi_gt_bboxes.append(gt_bbx_corner)
    
    times.append(time.time()-t)
np.savez(join(root_output, 'test_arealung_dilfill.npz'), confidences = multi_classifications, bbox = multi_bboxes, gt = multi_gt_bboxes, time = times)

all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_multiple(multi_bboxes, multi_classifications, multi_gt_bboxes, iou_threshold=0.1)    
    
    
plt.figure(figsize=(8, 6))

# Plot the FROC curve: Sensitivity vs False Positive Rate
# plt.plot(false_positive_rate_, sensitivity_,  linestyle='-', color='r', label='FROC Curve')
plt.plot(false_positive_rate[:1500], sensitivity[:1500],  linestyle='-', color='b', label='FROC Curve')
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
    
    
    
    
    
    
    












