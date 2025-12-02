# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 19:43:48 2025

@author: rizki
"""
import pickle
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
import matplotlib.pyplot as plt
# ==========================================

def do_normalization(in_volume, in_range, out_range=[0.0, 1.0]):
    dst_volume = np.copy(in_volume)
    slope = (float(out_range[1]) - float(out_range[0]))\
            / (float(in_range[1]) - float(in_range[0]))
    dst_volume = (dst_volume.astype(np.float64) - float(in_range[0])) * slope \
                 + float(out_range[0])
    dst_volume[dst_volume < out_range[0]] = out_range[0]
    dst_volume[dst_volume > out_range[1]] = out_range[1]
    return dst_volume

def get_voxel_spacing_from_mhd(mhd_file_name):
    reader = sitk.ImageFileReader()
    reader.SetFileName(mhd_file_name)
    reader.ReadImageInformation()
    return reader.GetSpacing()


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

from sklearn.cluster import DBSCAN
def remove_fp_with_dbscan(boxes, probs, eps=1.0, min_samples=2):
    # Convert boxes to the center coordinates for DBSCAN
    centers = boxes[:, :3]  # Only the (cx, cy, cz) coordinates
    # Perform DBSCAN clustering
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(centers)
    # Get the labels from DBSCAN
    labels = db.labels_
    # List to store the indices of the remaining boxes (representative and noise)
    remaining_indices = []

    # Add noise indices first (label -1 is noise)
    noise_indices = np.where(labels == -1)[0]
    remaining_indices.extend(noise_indices)

    # Process each cluster (excluding noise)
    for label in set(labels):
        if label == -1:
            continue  # Skip noise
        
        # Get the indices of boxes in this cluster
        cluster_indices = np.where(labels == label)[0]

        # Choose one representative box for the cluster
        # Option 1: Closest to the cluster center
        cluster_centers = centers[cluster_indices]
        cluster_center = np.mean(cluster_centers, axis=0)  # Mean center of the cluster
        distances = np.linalg.norm(cluster_centers - cluster_center, axis=1)  # Distance to cluster center
        representative_index = cluster_indices[np.argmin(distances)]  # Closest box

        # Option 2: Highest probability (uncomment to use this)
        representative_index = cluster_indices[np.argmax(probs[cluster_indices])]

        remaining_indices.append(representative_index)

    return np.array(remaining_indices)

def remove_n_merge_fp_with_dbscan(boxes, probs, eps=1.0, min_samples=2): 
    # boxes = bbx_center[small_clus, :];  probs = confident[small_clus]
    # Convert boxes to the center coordinates for DBSCAN
    centers = boxes[:, :3]  # Only the (cx, cy, cz) coordinates
    # Perform DBSCAN clustering
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(centers)
    labels = db.labels_

    # List to store the merged boxes and their probabilities
    merged_boxes = []
    merged_probs = []

    # Add noise (label -1 is noise, kept as is)
    noise_indices = np.where(labels == -1)[0]
    merged_boxes.extend(boxes[noise_indices])
    merged_probs.extend(probs[noise_indices])

    # Process each cluster (excluding noise)
    for label in set(labels):
        if label == -1:
            continue
        # Get indices of current cluster
        cluster_indices = np.where(labels == label)[0]
        cluster_boxes = boxes[cluster_indices]
        cluster_probs = probs[cluster_indices]

        # Merge boxes by finding the outer boundary
        # Convert cx, cy, cz, w, h, d -> xmin, ymin, zmin, xmax, ymax, zmax
        corners = np.zeros((len(cluster_boxes), 6))
        corners[:, :3] = cluster_boxes[:, :3] - cluster_boxes[:, 3:] / 2  # xmin, ymin, zmin
        corners[:, 3:] = cluster_boxes[:, :3] + cluster_boxes[:, 3:] / 2  # xmax, ymax, zmax
        
        # Get merged box in corner format
        merged_box = np.zeros(6)
        merged_box[:3] = np.min(corners[:, :3], axis=0)  # min corner
        merged_box[3:] = np.max(corners[:, 3:], axis=0)  # max corner
        
        # Convert merged box back to cx, cy, cz, w, h, d format
        merged_center = (merged_box[:3] + merged_box[3:]) / 2
        merged_size = merged_box[3:] - merged_box[:3]
        merged_box = np.concatenate([merged_center, merged_size])
        
        merged_prob = np.max(cluster_probs)  # Average probability

        merged_boxes.append(merged_box)
        merged_probs.append(merged_prob)

    return np.array(merged_boxes), np.array(merged_probs)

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

        # Sort predictions by confidence score : IMPORTAND: sorted HIGH-LOW confidence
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
    tp = np.sum(np.array(all_tp.to('cpu'))); fp =  np.sum(np.array(all_fp.to('cpu')))
    print(f'tp: {tp}, fp: {fp}, gt: {num_gt_total}')
    return all_froc_thresholds.cpu().numpy(), sensitivity, false_positive_rate

def calculate_fp_due_to_multiple_tp(bboxes_list, confidences_list, gt_mask_list, radii_list):
    """
    Calculate the number of false positives (FP) that meet TP conditions but are judged as FP due to multiple TPs.

    Args:
        bboxes_list (list of numpy arrays): Predicted bounding boxes for each dataset (unknown, 6).
        confidences_list (list of numpy arrays): Confidence scores for predictions (unknown,).
        gt_mask_list (list of numpy arrays): Ground truth pixel positions (num_of_labels, num_pixels, 3).
        radii_list (list of numpy arrays): Radii for each ground truth region.

    Returns:
        int: Number of false positives due to multiple TPs.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def compute_center_of_gravity(mask):
        return mask.to(torch.float32).mean(dim=0)

    fp_due_to_multiple_tp = 0

    for bboxes, confidences, gt_masks, radii in zip(bboxes_list, confidences_list, gt_mask_list, radii_list):
        # Move data to GPU
        bboxes = torch.tensor(bboxes, device=device)
        confidences = torch.tensor(confidences, device=device)
        gt_masks = [torch.tensor(mask, device=device) for mask in gt_masks]
        radii = torch.tensor(radii, device=device)

        # Sort predictions by confidence
        sorted_indices = torch.argsort(confidences, descending=True)
        bboxes = bboxes[sorted_indices]

        num_gt = len(gt_masks)
        gt_cogs = torch.stack([compute_center_of_gravity(mask) for mask in gt_masks])
        matched_gt = torch.zeros(num_gt, device=device)

        # Count predictions per ground truth
        gt_match_count = torch.zeros(num_gt, device=device)

        for pred_bbox in bboxes:
            pred_cog = torch.tensor([(pred_bbox[0] + pred_bbox[3]) / 2,
                                     (pred_bbox[1] + pred_bbox[4]) / 2,
                                     (pred_bbox[2] + pred_bbox[5]) / 2], device=device)

            for gt_idx, (gt_cog, radius) in enumerate(zip(gt_cogs, radii)):
                is_within_region = torch.any(
                    torch.all(torch.isclose(pred_cog.round(), gt_masks[gt_idx].to(pred_cog.dtype), atol=1e-1), dim=1)
                )
                is_within_radius = torch.norm(pred_cog - gt_cog) <= radius

                if is_within_region or is_within_radius:
                    gt_match_count[gt_idx] += 1
                    break

        # Count false positives due to multiple TPs
        # fp_due_to_multiple_tp += (gt_match_count > 1).sum().item()
        fp_due_to_multiple_tp += np.sum(np.array(gt_match_count.cpu()))-num_gt
    return fp_due_to_multiple_tp

def froc_curve_custom_gpu_ignoringFPonTP(bboxes_list, confidences_list, gt_mask_list, radii_list):
    # bboxes_list=[bounding_boxes_corner]; confidences_list=[confident]; gt_mask_list=[gt_masks]; radii_list=[gt_radii]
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

        num_pred = bboxes.shape[0]
        num_gt = len(gt_masks)
        num_gt_total += num_gt
        
        # Compute GT centers of gravity
        gt_cogs = torch.stack([compute_center_of_gravity(mask) for mask in gt_masks])
    
        # Initialize TP, FP, and match tracking
        tp = torch.zeros(num_pred, device=device)
        fp = torch.zeros(num_pred, device=device)
        matched_gt = torch.zeros(num_gt, device=device)
    
        # Step 1: Gather all candidate matches
        candidates = []
        for i, pred_bbox in enumerate(bboxes):
            pred_cog = torch.tensor([(pred_bbox[0] + pred_bbox[3]) / 2,
                                     (pred_bbox[1] + pred_bbox[4]) / 2,
                                     (pred_bbox[2] + pred_bbox[5]) / 2], device=device)
    
            for gt_idx, (gt_cog, radius) in enumerate(zip(gt_cogs, radii)):
                is_within_region = torch.any(
                    torch.all(torch.isclose(pred_cog.round(), gt_masks[gt_idx].to(pred_cog.dtype), atol=1e-1), dim=1)
                )
                is_within_radius = torch.norm(pred_cog - gt_cog) <= radius
    
                if is_within_region or is_within_radius:
                    # Store the candidate match: (pred_index, gt_index, distance, confidence)
                    distance = torch.norm(pred_cog - gt_cog).item()
                    candidates.append((i, gt_idx, distance, confidences[i].item()))
    
        # Step 2: Resolve duplicate matches (choose best matches)
        # candidates.sort(key=lambda x: (x[2], -x[3]))  # sort by distance
        candidates.sort(key=lambda x: (-x[3], x[2])) # sort by confi
        selected_preds = set()
    
        for i, gt_idx, _, _ in candidates:
            if matched_gt[gt_idx] == 0 and i not in selected_preds:
                tp[i] = 1
                matched_gt[gt_idx] = 1
                selected_preds.add(i)
    
        # Step 3: Mark false positives
        for i in range(num_pred):
            if i not in selected_preds:
                fp[i] = 1
    
        # Step 4: Filter ignored predictions
        tpfp_indices = [i[0] for i in candidates if i[0] not in selected_preds]
        valid_indices = [i for i in range(num_pred) if i not in tpfp_indices]
        tp = tp[valid_indices]
        fp = fp[valid_indices]
        confidences = confidences[valid_indices]
        
        all_tp.append(tp)
        all_fp.append(fp)
        all_froc_thresholds.append(confidences)
        
        # print(f'{torch.sum(tp)} - {nfp}/{num_pred}')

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

#===========================================================================
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as patches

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
from mpl_toolkits.mplot3d import Axes3D

def visualize_clusters(boxes, labels):
    """
    Visualize DBSCAN clustering in 3D.
    
    Args:
        boxes: (N, 3) numpy array of box centers (cx, cy, cz).
        labels: Cluster labels from DBSCAN (N,).
    """
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection='3d')

    unique_labels = set(labels)
    colors = plt.cm.get_cmap('tab20', len(unique_labels))

    for i, label in enumerate(unique_labels):
        # Noise points are labeled as -1 (plot them in gray)
        if label == -1:
            color = 'gray'
            marker = 'x'
            label_name = 'Noise'
        else:
            color = colors(i)
            marker = 'o'
            label_name = f'Cluster {label}'

        # Get points for this cluster
        cluster_points = boxes[labels == label]

        # Plot cluster points
        ax.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                   c=[color], marker=marker, label=label_name, s=50, alpha=0.7)

    ax.set_xlabel('X-axis')
    ax.set_ylabel('Y-axis')
    ax.set_zlabel('Z-axis')
    ax.set_title('DBSCAN Clustering')
    ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1))
    plt.show()


# os.chdir(r'D:\RIZKI\CHIBA\CAMPUS\Bleeding\paper2')
# import FROCextraxExcel
ranges = range(750,3000)

# data_npz = 'D:\Bleeding_DATA\split_withouthead'
# addr = r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\real_bleeding_experiments\anedet_anchor\yoloV3_1263'
# addr = r'D:\Bleeding_experiment_ObjDet\experiments\medmodel\v2'
# root_data = r'D:\Bleeding_DATA\withouthead'
data_npz = '/mnt/d/Bleeding_DATA/split_withouthead'
addr = '/mnt/d/Bleeding_experiment_ObjDet/experiments/anedet_e100_sc_exp_fullAggreEnd369'
root_data = '/mnt/d/Bleeding_DATA/withouthead'
root_multi = r''
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
step_num = 0.1
max_fps = 0
src_fps = []
src_sensitivity = []
out_data = []
dats = range(1,2)
# dats = [1]
n_model = 'last_0.7_test_withoutnms_wsl.pkl' # best | last
mode_ = 'test'; val_list = [0, 6, 1, 2, 3, 4, 5]
n_ch = 3
times = []
for i in dats:
    # i =1
    
    # path_i = join(addr, 'test'+str(i), n_model+'_0.7_test_withoutnms.npz')
    # cc = np.load(path_i , allow_pickle = True)
    # multi_classifications_ = cc['confidences']   ;  multi_bboxes_ = cc['bbox'] ; multi_gt_bboxes_ = cc['gt']
    
    path_i = join(addr, 'test'+str(i), n_model)
    with open(path_i, 'rb') as f:
        cc = pickle.load(f)
    multi_classifications_ = [np.array(i).astype(np.float16) for i in cc['confidences']]
    multi_bboxes_ = [np.array(i).astype(np.float16) for i in cc['bbox']]
    multi_gt_bboxes_ = [np.array(i).astype(np.float16) for i in  cc['gt']]
    
    if mode_=='val':
        i = val_list[i]
        
    data_npz_i = join(data_npz, 'group_'+str(i)+'.txt')
    in_path_list = []
    with open(data_npz_i, 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))
            
    multi_classifications = []; multi_bboxes_cor = []; multi_bboxes_cen = [];
    gt_masks_all = []; gt_radii_all = []
    for it, ids in enumerate(in_path_list):
    # for it in range(9,12):
        print(it)
        # it = 0; ids = in_path_list[it]
        org_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
        org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
        multi_mask = io.imread(join(root_data, ids, 'mutimask.mhd'), plugin='simpleitk')
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'ori.mhd'))
        z, x, y = np.array(org_mask.shape)
        
        gt_masks, gt_radii = create_gt_masks_for_case(org_label)
        
        gt_masks_all.append(gt_masks)
        gt_radii_all.append(gt_radii)
        
        t = time.time()
        
        s = multi_classifications_[it]>0.95
        p_classifications = multi_classifications_[it][s]
        p_bboxes = multi_bboxes_[it][s]
        
        #  small boxes removal
        # small_size = 7 #->. px
        # print(f'px: {int(round(small_size/voxel_spacing[0]))}')
        # small_size = int(round(small_size/voxel_spacing[0]))
        p_bboxes, p_classifications = remove_small_boxes(p_bboxes, p_classifications, min_size=5)
        # p_bboxes, p_classifications = remove_large_boxes(p_bboxes, p_classifications, max_size=30)
        # multi organ removal & body
        ss = []
        for ik, bbi in  enumerate(p_bboxes):
            zz = z-1 if round(bbi[0])>z-1 else round(bbi[0])
            xx = x-1 if round(bbi[1])>x-1 else round(bbi[1])
            yy = y-1 if round(bbi[2])>y-1 else round(bbi[2])
            # if org_mask[zz, xx, yy] == 1:
            if org_mask[zz, xx, yy] == 1 and multi_mask[zz, xx, yy] == 0  :
                ss.append(ik)
        ss = np.array(ss)
        p_classifications = p_classifications[ss]
        p_bboxes = p_bboxes[ss]
        
        
        # threshold = 0.3 # Adjust this to what you want (e.g., overlap 30% ->> >30% will be eliminate)
        # ss = []
        # for ik, bbi in enumerate(p_bboxes):
        #     # Get the bounding box coordinates (round and clip to image size)
        #     bbi = convert_center_to_corners(bbi)
        #     z_min = max(0, int(np.floor(bbi[0])))
        #     x_min = max(0, int(np.floor(bbi[1])))
        #     y_min = max(0, int(np.floor(bbi[2])))
        
        #     z_max = min(z, int(np.ceil(bbi[3])))
        #     x_max = min(x, int(np.ceil(bbi[4])))
        #     y_max = min(y, int(np.ceil(bbi[5])))
        
        #     # Extract the mask region corresponding to this box
        #     mask_crop = multi_mask[z_min:z_max, x_min:x_max, y_min:y_max]
        
        #     # Calculate overlap
        #     overlap_voxels = np.sum(mask_crop > 0)
        #     total_voxels = mask_crop.size
        
        #     # Avoid zero division
        #     if total_voxels == 0:
        #         overlap_ratio = 0
        #     else:
        #         overlap_ratio = overlap_voxels / total_voxels
        
        #     # If overlap is low enough, keep the box
        #     if overlap_ratio < threshold:
        #         ss.append(ik)
        # ss = np.array(ss)
        # p_classifications = p_classifications[ss]
        # p_bboxes = p_bboxes[ss]
        #=========== hybrid mns
        # bbx_center, confident = hybrid_nms(p_bboxes, p_classifications , threshold=0.1)
        # ===== soft-nms
        # bbx_center, confident = fast_approx_soft_nms(p_bboxes, p_classifications, iou_threshold=0.3, top_k=4000)
        #======= calculate mns
        
        bounding_boxes_gpu = torch.tensor(p_bboxes, dtype=torch.float32).cuda().to(device)
        classifications_gpu = torch.tensor(p_classifications, dtype=torch.float32).cuda().to(device)
        keep = nms_3d_optimized_GPU(bounding_boxes_gpu, classifications_gpu, iou_threshold=0.1)
        keep = keep.cpu().numpy()
        bbx_center = p_bboxes[keep]
        confident  = p_classifications[keep]
        # bbx_center = p_bboxes.copy()
        # confident  = p_classifications.copy()
        # =========
        # Clusterd removal
        min_size = 10 # --> px
        # min_size = int(round(min_size/voxel_spacing[0]))
        # # # Identify small boxes
        # small_clus = np.where(np.min(bbx_center[:, 3:6], axis=1) < min_size)[0]
        # small_clus = np.where(confident > 0.95)[0]
        # # # Apply DBSCAN to small boxes only
        # clus_keep = remove_fp_with_dbscan(bbx_center[small_clus,:], confident[small_clus], eps=min_size, min_samples=2)    
        # clus_keep = remove_fp_with_dbscan(bbx_center, confident, eps=min_size, min_samples=2)    
        # print(f'remove: {len(confident)-len(clus_keep)}')
        # bbx_center = bbx_center[clus_keep]
        # confident = confident[clus_keep]
        
        # Map indices back to the original indices of bbx_center
        # clus_keep_global = small_clus[clus_keep]
        # Find indices to eliminate (small boxes not in clus_keep_global)
        # elim = np.array([i for i in small_clus if i not in clus_keep_global])
        # elim = clus_keep.copy()
       
        # Remove clustered small boxes
        # bbx_center = np.delete(bbx_center, elim, 0)
        # confident = np.delete(confident, elim, 0)
        # ================ 
        # bounding_boxes_corner = np.array([convert_center_to_corners(bbox) for bbox in bbx_center])
        # cc, ss, ff = froc_curve_custom_gpu([bounding_boxes_corner], [confident], [gt_masks], [gt_radii])
        #======= merge clustered =====
        # bbx_center_m, confident_m = remove_n_merge_fp_with_dbscan(bbx_center, confident, eps=min_size, min_samples=2)
        # Apply DBSCAN to small boxes only
        # merged_boxes, merged_probs = remove_n_merge_fp_with_dbscan(bbx_center[small_clus, :], confident[small_clus], eps=5, min_samples=2)
        # Remove small clustered boxes and replace them with merged ones
        # bbx_center = np.delete(bbx_center, small_clus, 0)
        # confident = np.delete(confident, small_clus, 0)
        # bbx_center = np.vstack([bbx_center, merged_boxes])
        # confident = np.concatenate([confident, merged_probs])
        # =========================
        # bbx_center = bbx_center_m.copy(); confident = confident_m.copy()
        
        bounding_boxes_corner = np.array([convert_center_to_corners(bbox) for bbox in bbx_center])
        multi_bboxes_cen.append(bbx_center)
        multi_bboxes_cor.append(bounding_boxes_corner)
        multi_classifications.append(confident)
        times.append(time.time()-t)
        # ===== showing 
        # s = confident>0.95
        # pbbx= bounding_boxes_corner[s]
        # pconf = confident[s]
        # gt_bbx, n_labels = extract_real_center_from_mask(org_label)
        # gt_bbx_corner = np.array([convert_center_to_corners(bbox) for bbox in np.array(gt_bbx)])
        
        # org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        # normalized_volume = do_normalization(org_volume, [-100, 200])
        
        # gt_bx = np.array([np.int16(np.mean(mask,0)) for mask in gt_masks])
        
        # for si in range(10, z , 10):
        #     visualize_predictions_with_confidence(normalized_volume, pbbx, pconf, gt_bbx_corner, si)
        
        
        # for yi in gt_bx[:,0]:
        #     for si in range(yi-5, yi+5,2):
        #         visualize_predictions_with_confidence(normalized_volume, pbbx, pconf, gt_bbx_corner, si)
        
        # cc, ss, ff = froc_curve_custom_gpu([bounding_boxes_corner], [confident], [gt_masks], [gt_radii])
        # print(f'sensitiv: {np.max(ss)} - FP {np.max(ff)}')
        # nfp = calculate_fp_due_to_multiple_tp([bounding_boxes_corner], [confident], [gt_masks], [gt_radii])
        # print(nfp)
        
    # calculate_fp_due_to_multiple_tp(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
    
    all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_custom_gpu(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
    # all_froc_thresholds, sensitivity, false_positive_rate = FROCextraxExcel.froc_curve_custom_gpu(
    #     multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all, 
    #     output_excel = join(addr,f'test{i}', 'allcandidate.xlsx'))
    
    # all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_custom_gpu_ignoringFPonTP(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
    # plt.plot(false_positive_rate, sensitivity)
    # plt.yticks(np.arange(0, 1.1, 0.1))
    # plt.pause(0.1)
    # fps_sc_exp_98s_5_fpred = false_positive_rate.copy()
    # sen_sc_exp_98s_aspp5_fpred = sensitivity.copy()
    
    
    print(np.max(sensitivity))
    fps_num = false_positive_rate[-1]
    if(fps_num > max_fps):
        max_fps = fps_num
    
    src_fps.append(false_positive_rate)
    src_sensitivity.append(sensitivity)

fig, ax = plt.subplots(1)
colors = ['r', 'b', 'g', 'm', 'c', 'k']
for c in range(len(src_fps)):
    ax.plot(src_fps[c], src_sensitivity[c]*100, colors[c])
ax.set_xlabel('Number of false positives [/case]', fontsize=12)
ax.set_ylabel('Sensitivity [%]', fontsize=12)
ax.legend([ 'f_1', 'f_2', 'f_3', 'f_4', 'f_5', 'f_6'],loc="lower right")
# plt.yticks(np.arange(0, 110, 10))
# plt.xticks(np.arange(0, 800, 100))
ax.grid()
# plt.xlim(0,500)
# plt.ylim(20,90)
fig.set_dpi(160)
plt.show()

# dst_fps = np.arange(0, max_fps + step_num, step_num)
# out_data.append(list(dst_fps))
# for i in range(len(dats)):
#     dst_sensitivity = np.interp(dst_fps, src_fps[i], src_sensitivity[i])
#     out_data.append(list(dst_sensitivity))

# outdata = np.array(out_data[1:])
# dst_sc_exp_95s_aspp369_fp = dst_fps.copy()
# avr_sc_exp_95s_aspp369_fp = np.average(outdata, axis = 0)
# arr_sc_exp_95s_aspp369_fp = np.std(outdata, axis = 0)

# fig, ax = plt.subplots(1)
# # ax.plot(dst_fps_val1, avr_v1, 'r-')
# ax.plot(dst_sc_exp_95s_aspp369_fp, avr_sc_exp_95s_aspp369_fp*100, 'k-')
# ax.plot(dst_sc_exp_95s_aspp369_fp_sf80, avr_sc_exp_95s_aspp369_fp_sf80*100, 'b-')
# # ax.plot(dst_sc_exp_95s_aspp123_s5_mo_nms, avr_sc_exp_95s_aspp123_s5_mo_nms*100, 'b-')
# # ax.plot(dst_sc_exp_95s_aspp369_s5_mo_nms, avr_sc_exp_95s_aspp369_s5_mo_nms*100, 'g-')
# # ax.plot(dst_sc_exp_95s_aspp369_s5_mo03_nms, avr_sc_exp_95s_aspp369_s5_mo03_nms*100, 'g-')


# ax.set_xlabel('Number of false positives [/case]', fontsize=12)
# ax.set_ylabel('Sensitivity [%]', fontsize=12)
# ax.legend([ '48 or half','16', '3D object detection + ASPP', 'annedetASPP Small-LargeFOV+FPred', 'annedetASPP_s5L20', 'annedetASPP_gbm10'],loc="lower right")
# plt.yticks(np.arange(0, 110, 10))
# plt.xticks(np.arange(0, 650, 50))
# plt.ylim(0,100)
# plt.xlim(0,650)
# ax.grid()
# fig.set_dpi(160)
# plt.show()




# fig, ax = plt.subplots(1)
# ax.plot(dst_fps_val1, avr_v1, 'r-', label = 'U-Net# base [   ]')
# ax.fill_between(dst_fps_val1, avr_v1-arr_v1, avr_v1+arr_v1, lw=1, color='red', alpha=0.1, label="_nolegend_")

# ax.plot(dst_sc_exp_95s_s5_mo_nms, avr_sc_exp_95s_s5_mo_nms*100, 'b-', label = '3D object detection')
# ax.fill_between(dst_sc_exp_95s_s5_mo_nms, avr_sc_exp_95s_s5_mo_nms*100-arr_sc_exp_95s_s5_mo_nms*100,
#                 avr_sc_exp_95s_s5_mo_nms*100+arr_sc_exp_95s_s5_mo_nms*100, lw=1, color='blue',
#                 label="_nolegend_", alpha=0.1)

# ax.plot(dst_sc_exp_95s_aspp369_s5_mo03_nms, avr_sc_exp_95s_aspp369_s5_mo03_nms*100, 'g-',label = '3D object detection + ASPP')
# ax.fill_between(dst_sc_exp_95s_aspp369_s5_mo03_nms, avr_sc_exp_95s_aspp369_s5_mo03_nms*100-arr_sc_exp_95s_aspp369_s5_mo03_nms*100,
#                 avr_sc_exp_95s_aspp369_s5_mo03_nms*100+arr_sc_exp_95s_aspp369_s5_mo03_nms*100, lw=1, color='green',
#                 label="_nolegend_", alpha=0.1)


# ax.set_xlabel('Number of false positives [/case]', fontsize=12)
# ax.set_ylabel('Sensitivity [%]', fontsize=12)
# ax.legend(loc="lower right")
# plt.yticks(np.arange(0, 110, 10))
# plt.xticks(np.arange(0, 650, 50))
# plt.ylim(0,100)
# plt.xlim(0,650)
# ax.grid()
# fig.set_dpi(160)
# plt.show()




# fig, ax = plt.subplots(1)
# ax.plot(dst_fps_test, avr_, 'r-')
# ax.plot(dst_sc_exp_98s_aspp369_SMN3, avr_sc_exp_95s_aspp369_SMN3*100, 'k-')
# # ax.plot(fps_sc_exp_95s_cbam_ori, sen_sc_exp_95s_cbam_ori*100, 'b-')
# # ax.plot(fps_sc_exp_95s_cbam_sp_ori, sen_sc_exp_95s_cbam_sp_ori*100, 'c-')

# ax.plot(fps_sc_exp_95s_aggrelite_ori, sen_sc_exp_95s_aggrelite_ori*100, 'm-')
# ax.plot(fps_sc_exp_95s_aggre_ori, sen_sc_exp_95s_aggre_ori*100, 'r-')
# # ax.plot(fps_sc_exp_95s_fullagrre_ori, sen_sc_exp_95s_fullagrre_ori*100, 'g-')
# ax.plot(fps_sc_exp_98s_aspp369, sen_sc_exp_98s_aspp369*100, 'g-')


# ax.set_xlabel('Number of false positives [/case]', fontsize=12)
# ax.set_ylabel('Sensitivity [%]', fontsize=12)
# ax.legend([ 'baseline', 'Local Aggregation', 'Aggregation', 'ASPP'],loc="lower right")
# plt.yticks(np.arange(0, 110, 10))
# # plt.xlim(0,500)
# plt.ylim(0,100)
# ax.grid()
# fig.set_dpi(160)
# plt.show()

# fig, ax = plt.subplots(1)
# ax.plot(fps_sc_exp_98s_fpred, sen_sc_exp_98s_fpred*100, 'k-')
# # ax.plot(fps_sc_exp_98s_cbam_fpred, sen_sc_exp_98s_cbam_fpred*100, 'b-')
# # ax.plot(fps_sc_exp_98s_cbam_sp_fpred, sen_sc_exp_98s_cbam_sp_fpred*100, 'c-')

# ax.plot(fps_sc_exp_98s_aggrelite_fpred, sen_sc_exp_98s_aggrelite_fpred*100, 'm-')
# ax.plot(fps_sc_exp_98s_aggre_fpred, sen_sc_exp_98s_aggre_fpred*100, 'r-')
# ax.plot(fps_sc_exp_98s_aspp369_fpred, sen_sc_exp_98s_aspp369_fpred*100, 'g-')
# ax.plot(fps_sc_exp_98s_mhsa_fpred, sen_sc_exp_98s_mhsa_fpred*100, 'y-')
# # ax.plot(fps_sc_exp_95s_aug8, sen_sc_exp_95s_aug8*100, 'k-')

# ax.set_xlabel('Number of false positives [/case]', fontsize=12)
# ax.set_ylabel('Sensitivity [%]', fontsize=12)
# ax.legend([ 'baseline-fpred', 'Local Aggregation-fpred', 'Aggregation-fpred', 'ASPP-fpred'],loc="lower right")
# plt.yticks(np.arange(0, 110, 10))
# # plt.xlim(0,500)
# plt.ylim(0,90)
# ax.grid()
# fig.set_dpi(160)
# plt.show()







