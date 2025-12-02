# -*- coding: utf-8 -*-
"""
Created on Thu Jan 16 19:43:48 2025

@author: rizki
"""
import pickle
import json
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
from sklearn.neighbors import NearestNeighbors

# ==========================================
os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import convert_center_to_corners, do_normalization, remove_small_boxes, get_voxel_spacing_from_mhd

def load_jsonnya(add_json):
    with open(add_json, 'r') as f:
        data = json.load(f)
    combined = []
    for item in data:
        # labels = item["labels"]
        bbox = item["bbox"]
        bbox_array = [
            bbox["z_min"], bbox["y_min"], bbox["x_min"],
            bbox["z_max"], bbox["y_max"], bbox["x_max"]
        ]
        # combined.append(labels + bbox_array)
        combined.append(bbox_array)
    
    combined_np = np.array(combined)
    return combined_np


def resize_ct_and_boxes_to_target(ct, boxes, target_shape):
    """
    Resize 3D CT image to a target shape, and scale bounding boxes accordingly.
    
    Parameters:
        ct: ndarray, shape (D, H, W)
        boxes: list of [zmin, ymin, xmin, zmax, ymax, xmax]
        target_shape: tuple of ints, desired shape (D', H', W')

    Returns:
        resized_ct: ndarray, shape target_shape
        resized_boxes: list of resized bounding boxes
    """
    original_shape = ct.shape  # (D, H, W)
    scale_factors = [t / o for t, o in zip(target_shape, original_shape)]  # [scale_z, scale_y, scale_x]

    # Resize image with linear interpolation
    ct_resized = resize(ct, target_shape, order=1, mode='edge', anti_aliasing=True, preserve_range=True)

    # Resize boxes
    resized_boxes = []
    for b in boxes:
        zmin, ymin, xmin, zmax, ymax, xmax = b
        zmin = zmin * scale_factors[0]
        ymin = ymin * scale_factors[1]
        xmin = xmin * scale_factors[2]
        zmax = zmax * scale_factors[0]
        ymax = ymax * scale_factors[1]
        xmax = xmax * scale_factors[2]
        resized_boxes.append([zmin, ymin, xmin, zmax, ymax, xmax])

    return ct_resized.astype(ct.dtype), resized_boxes

def eliminate_clip_boxes_to_im(boxes, im_shape):
    """
    Clips multiple 3D boxes to the given VOI shape and removes boxes whose centers lie outside.

    Parameters:
        boxes (ndarray): Array of shape (N, 6), where each box is [cz, cy, cx, dz, dy, dx].
        im_shape (tuple): Shape of the VOI (D, H, W).

    Returns:
        clipped_boxes (ndarray): Array of valid clipped boxes within the VOI.
    """
    D, H, W = im_shape
    valid_boxes = []
    keep_i = []
    for i, box in enumerate(boxes):
        cz, cy, cx, dz, dy, dx = box
        zmin = cz - dz / 2
        zmax = cz + dz / 2
        ymin = cy - dy / 2
        ymax = cy + dy / 2
        xmin = cx - dx / 2
        xmax = cx + dx / 2

        # Check if the box center is within the VOI
        if not (0 <= cz < D and 0 <= cy < H and 0 <= cx < W):
            continue  # skip this box
        
        keep_i.append(i)
        # Clip the box bounds to the VOI
        zmin = max(0, zmin)
        zmax = min(D, zmax)
        ymin = max(0, ymin)
        ymax = min(H, ymax)
        xmin = max(0, xmin)
        xmax = min(W, xmax)

        # Recalculate center and size
        dz_clipped = zmax - zmin
        dy_clipped = ymax - ymin
        dx_clipped = xmax - xmin
        cz_clipped = zmin + dz_clipped / 2
        cy_clipped = ymin + dy_clipped / 2
        cx_clipped = xmin + dx_clipped / 2

        clipped_box = [cz_clipped, cy_clipped, cx_clipped, dz_clipped, dy_clipped, dx_clipped]
        valid_boxes.append(clipped_box)

    return np.array(valid_boxes, dtype=np.float32) , np.array(keep_i)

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

def auto_tune_eps(box_centers, k=5, percentile=50):
    """
    Automatically tune the eps parameter for DBSCAN based on distances between centers.
    
    Args:
        box_centers (np.ndarray): Array of shape (N, 6) in [cx, cy, cz, w, h, d] format.
        k (int): Number of neighbors to consider.
        percentile (float): Percentile of distance distribution to use as eps.

    Returns:
        float: Estimated eps value.
    """
    if box_centers.shape[1] != 6:
        raise ValueError("Expected box_centers to be of shape (N, 6) with format [cx, cy, cz, w, h, d].")

    centers_only = box_centers[:, :3]  # Extract [cx, cy, cz] only

    # Compute k-nearest neighbor distances
    nbrs = NearestNeighbors(n_neighbors=k+1).fit(centers_only)
    distances, _ = nbrs.kneighbors(centers_only)

    kth_distances = distances[:, k]  # Distance to the k-th nearest neighbor
    eps = np.percentile(kth_distances, percentile)

    return eps

def remove_n_merge_fp_with_dbscan_v2(boxes, probs, eps=1.0, min_samples=2, merge_mode="outer"):
    """
    Merge overlapping boxes using DBSCAN clustering.

    Args:
        boxes (ndarray): (N, 6) boxes in [cx, cy, cz, w, h, d] format
        probs (ndarray): (N,) confidence scores
        eps (float): DBSCAN clustering radius
        min_samples (int): Minimum samples for a core point in DBSCAN
        merge_mode (str): 'outer' for enclosing box, 'average' for mean center and size

    Returns:
        merged_boxes (ndarray): (M, 6) merged boxes
        merged_probs (ndarray): (M,) merged confidence scores
    """
    centers = boxes[:, :3]  # Only use center coordinates for clustering
    db = DBSCAN(eps=eps, min_samples=min_samples).fit(centers)
    labels = db.labels_

    merged_boxes = []
    merged_probs = []

    # Keep noise boxes (label == -1) as-is
    noise_indices = np.where(labels == -1)[0]
    merged_boxes.extend(boxes[noise_indices])
    merged_probs.extend(probs[noise_indices])

    # Process each cluster (excluding noise)
    for label in set(labels):
        if label == -1:
            continue

        cluster_indices = np.where(labels == label)[0]
        cluster_boxes = boxes[cluster_indices]
        cluster_probs = probs[cluster_indices]

        if merge_mode == "outer":
            # Convert to corner format
            corners = np.zeros((len(cluster_boxes), 6))
            corners[:, :3] = cluster_boxes[:, :3] - cluster_boxes[:, 3:] / 2  # xmin
            corners[:, 3:] = cluster_boxes[:, :3] + cluster_boxes[:, 3:] / 2  # xmax

            merged_box = np.zeros(6)
            merged_box[:3] = np.min(corners[:, :3], axis=0)
            merged_box[3:] = np.max(corners[:, 3:], axis=0)

            # Back to center-size format
            merged_center = (merged_box[:3] + merged_box[3:]) / 2
            merged_size = merged_box[3:] - merged_box[:3]
            merged_box = np.concatenate([merged_center, merged_size])

        elif merge_mode == "average":
            merged_center = np.mean(cluster_boxes[:, :3], axis=0)
            merged_size = np.mean(cluster_boxes[:, 3:], axis=0)
            merged_box = np.concatenate([merged_center, merged_size])

        else:
            raise ValueError(f"Invalid merge_mode: {merge_mode}. Use 'outer' or 'average'.")

        merged_prob = np.max(cluster_probs)  # or np.mean if you prefer averaging
        merged_boxes.append(merged_box)
        merged_probs.append(merged_prob)

    return np.array(merged_boxes), np.array(merged_probs)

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

def froc_curve_box_custom_gpu_v2(bboxes_list, confidences_list, gt_bboxes_list, mode='center', iou_threshold=0.1, ignored_multiboxes = False):
    """
    GPU-accelerated FROC curve based on predicted bounding boxes and ground truth boxes.

    Args:
        bboxes_list (list of numpy arrays): Predicted boxes (N, 6) per case: (xmin, ymin, zmin, xmax, ymax, zmax)
        confidences_list (list of numpy arrays): Confidence scores per case
        gt_bboxes_list (list of numpy arrays): Ground truth boxes per case (M, 6)
        mode (str): Matching mode - 'center' or 'iou'
        iou_threshold (float): Threshold for IoU matching

    Returns:
        tuple: (thresholds, sensitivity, false positive rate)
    """
    # bboxes_list = multi_bboxes_cor ; confidences_list = multi_classifications; gt_bboxes_list =  gt_bbx_corner; mode='center'
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    all_tp, all_fp, all_scores = [], [], []
    num_gt_total = 0
    num_images = len(bboxes_list)

    def compute_iou(box1, box2):
        # Intersection box
        inter_min = torch.max(box1[:3], box2[:3])
        inter_max = torch.min(box1[3:], box2[3:])
        inter = torch.clamp(inter_max - inter_min, min=0)
        inter_vol = inter.prod()

        # Union volume
        vol1 = (box1[3:] - box1[:3]).prod()
        vol2 = (box2[3:] - box2[:3]).prod()
        union_vol = vol1 + vol2 - inter_vol

        return inter_vol / union_vol if union_vol > 0 else torch.tensor(0.0, device=device)

    for pred_boxes_np, conf_np, gt_boxes_np in zip(bboxes_list, confidences_list, gt_bboxes_list):
        pred_boxes = torch.tensor(pred_boxes_np, dtype=torch.float32, device=device)
        confidences = torch.tensor(conf_np, dtype=torch.float32, device=device)
        gt_boxes = torch.tensor(gt_boxes_np, dtype=torch.float32, device=device)

        num_gt = len(gt_boxes)
        num_pred = len(pred_boxes)
        num_gt_total += num_gt

        # Sort predictions by confidence
        sorted_idx = torch.argsort(confidences, descending=True)
        pred_boxes = pred_boxes[sorted_idx]
        confidences = confidences[sorted_idx]

        tp = torch.zeros(num_pred, device=device)
        fp = torch.zeros(num_pred, device=device)
        matched_gt = torch.zeros(num_gt, dtype=torch.bool, device=device)

        for i, pred in enumerate(pred_boxes):
            pred_center = (pred[:3] + pred[3:]) / 2
            matched = False
        
            for j, gt in enumerate(gt_boxes):
                if mode == 'center':
                    gt_min, gt_max = gt[:3], gt[3:]
                    if torch.all(pred_center >= gt_min) and torch.all(pred_center <= gt_max):
                        if not matched_gt[j]:
                            tp[i] = 1
                            matched_gt[j] = True
                        elif not ignored_multiboxes:
                            fp[i] = 1
                        matched = True
                        break
        
                elif mode == 'iou':
                    iou = compute_iou(pred, gt)
                    if iou >= iou_threshold:
                        if not matched_gt[j]:
                            tp[i] = 1
                            matched_gt[j] = True
                        elif not ignored_multiboxes:
                            fp[i] = 1
                        matched = True
                        break
        
            if not matched:
                fp[i] = 1

        all_tp.append(tp)
        all_fp.append(fp)
        all_scores.append(confidences)

    # Concatenate across all images
    all_tp = torch.cat(all_tp)
    all_fp = torch.cat(all_fp)
    all_scores = torch.cat(all_scores)

    # Sort by confidence
    sorted_idx = torch.argsort(all_scores, descending=True)
    all_tp = all_tp[sorted_idx]
    all_fp = all_fp[sorted_idx]
    all_scores = all_scores[sorted_idx]

    # Compute cumulative sums
    tp_cumsum = torch.cumsum(all_tp, dim=0)
    fp_cumsum = torch.cumsum(all_fp, dim=0)

    sensitivity = (tp_cumsum / num_gt_total).cpu().numpy()
    fpr = (fp_cumsum / num_images).cpu().numpy()

    tp = int(tp_cumsum[-1].item())
    fp = int(fp_cumsum[-1].item())
    print(f'TP: {tp}, FP: {fp}, GT: {num_gt_total}')

    return all_scores.cpu().numpy(), sensitivity, fpr

def froc_and_pr_curve_box_custom_gpu_v2(
    bboxes_list, confidences_list, gt_bboxes_list,
    mode='center', iou_threshold=0.1, ignored_multiboxes=False
):
    """
    Returns:
        all_scores: sorted confidences
        sensitivity: recall for FROC
        fpr: false positives per image
        precision: precision for PR curve
        recall: recall for PR curve
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    all_tp, all_fp, all_scores = [], [], []
    num_gt_total = 0
    num_images = len(bboxes_list)

    def compute_iou(box1, box2):
        inter_min = torch.max(box1[:3], box2[:3])
        inter_max = torch.min(box1[3:], box2[3:])
        inter = torch.clamp(inter_max - inter_min, min=0)
        inter_vol = inter.prod()

        vol1 = (box1[3:] - box1[:3]).prod()
        vol2 = (box2[3:] - box2[:3]).prod()
        union_vol = vol1 + vol2 - inter_vol

        return inter_vol / union_vol if union_vol > 0 else torch.tensor(0.0, device=device)

    for pred_boxes_np, conf_np, gt_boxes_np in zip(bboxes_list, confidences_list, gt_bboxes_list):
        pred_boxes = torch.tensor(pred_boxes_np, dtype=torch.float32, device=device)
        confidences = torch.tensor(conf_np, dtype=torch.float32, device=device)
        gt_boxes = torch.tensor(gt_boxes_np, dtype=torch.float32, device=device)

        num_gt = len(gt_boxes)
        num_pred = len(pred_boxes)
        num_gt_total += num_gt

        sorted_idx = torch.argsort(confidences, descending=True)
        pred_boxes = pred_boxes[sorted_idx]
        confidences = confidences[sorted_idx]

        tp = torch.zeros(num_pred, device=device)
        fp = torch.zeros(num_pred, device=device)
        matched_gt = torch.zeros(num_gt, dtype=torch.bool, device=device)

        for i, pred in enumerate(pred_boxes):
            pred_center = (pred[:3] + pred[3:]) / 2
            matched = False

            for j, gt in enumerate(gt_boxes):
                if mode == 'center':
                    gt_min, gt_max = gt[:3], gt[3:]
                    if torch.all(pred_center >= gt_min) and torch.all(pred_center <= gt_max):
                        if not matched_gt[j]:
                            tp[i] = 1
                            matched_gt[j] = True
                        elif not ignored_multiboxes:
                            fp[i] = 1
                        matched = True
                        break

                elif mode == 'iou':
                    iou = compute_iou(pred, gt)
                    if iou >= iou_threshold:
                        if not matched_gt[j]:
                            tp[i] = 1
                            matched_gt[j] = True
                        elif not ignored_multiboxes:
                            fp[i] = 1
                        matched = True
                        break

            if not matched:
                fp[i] = 1

        all_tp.append(tp)
        all_fp.append(fp)
        all_scores.append(confidences)

    # Combine predictions across images
    all_tp = torch.cat(all_tp)
    all_fp = torch.cat(all_fp)
    all_scores = torch.cat(all_scores)

    # Sort by score
    sorted_idx = torch.argsort(all_scores, descending=True)
    all_tp = all_tp[sorted_idx]
    all_fp = all_fp[sorted_idx]
    all_scores = all_scores[sorted_idx]

    # Cumulative sums
    tp_cumsum = torch.cumsum(all_tp, dim=0)
    fp_cumsum = torch.cumsum(all_fp, dim=0)

    # FROC metrics
    sensitivity = (tp_cumsum / num_gt_total).cpu().numpy()
    fpr = (fp_cumsum / num_images).cpu().numpy()

    # PR metrics
    precision = (tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)).cpu().numpy()
    recall = sensitivity.copy()  # same as recall

    tp = int(tp_cumsum[-1].item())
    fp = int(fp_cumsum[-1].item())
    print(f'TP: {tp}, FP: {fp}, GT: {num_gt_total}')

    return (
        all_scores.cpu().numpy(),
        sensitivity, fpr,
        precision, recall
    )
def classify_predictions_vs_gt(bboxes_list, confidences_list, gt_bboxes_list, 
                               mode='center', iou_threshold=0.1, ignored_multiboxes=False):
    """
    Classify each predicted box as TP, FP, or IGNORED (like in FROC).
    Returns a list of per-case labels aligned with input bboxes_list.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []

    def compute_iou(box1, box2):
        inter_min = torch.max(box1[:3], box2[:3])
        inter_max = torch.min(box1[3:], box2[3:])
        inter = torch.clamp(inter_max - inter_min, min=0)
        inter_vol = inter.prod()
        vol1 = (box1[3:] - box1[:3]).prod()
        vol2 = (box2[3:] - box2[:3]).prod()
        union_vol = vol1 + vol2 - inter_vol
        return inter_vol / union_vol if union_vol > 0 else torch.tensor(0.0, device=device)

    for pred_boxes_np, conf_np, gt_boxes_np in zip(bboxes_list, confidences_list, gt_bboxes_list):
        pred_boxes = torch.tensor(pred_boxes_np, dtype=torch.float32, device=device)
        confidences = torch.tensor(conf_np, dtype=torch.float32, device=device)
        gt_boxes = torch.tensor(gt_boxes_np, dtype=torch.float32, device=device)

        # Sort by confidence
        sorted_idx = torch.argsort(confidences, descending=True)
        pred_boxes = pred_boxes[sorted_idx]
        confidences = confidences[sorted_idx]

        labels = [""] * len(pred_boxes)
        matched_gt = torch.zeros(len(gt_boxes), dtype=torch.bool, device=device)

        for i, pred in enumerate(pred_boxes):
            pred_center = (pred[:3] + pred[3:]) / 2
            matched = False

            for j, gt in enumerate(gt_boxes):
                if mode == 'center':
                    if torch.all(pred_center >= gt[:3]) and torch.all(pred_center <= gt[3:]):
                        if not matched_gt[j]:
                            labels[i] = "TP"
                            matched_gt[j] = True
                        elif not ignored_multiboxes:
                            labels[i] = "FP"
                        else:
                            labels[i] = "IGNORED"
                        matched = True
                        break

                elif mode == 'iou':
                    iou = compute_iou(pred, gt)
                    if iou >= iou_threshold:
                        if not matched_gt[j]:
                            labels[i] = "TP"
                            matched_gt[j] = True
                        elif not ignored_multiboxes:
                            labels[i] = "FP"
                        else:
                            labels[i] = "IGNORED"
                        matched = True
                        break

            if not matched:
                labels[i] = "FP"

        # Undo sorting (so labels match original order of bboxes_list input)
        unsorted_labels = [""] * len(labels)
        for idx, sidx in enumerate(sorted_idx.cpu().numpy()):
            unsorted_labels[sidx] = labels[idx]

        results.append(unsorted_labels)

    return results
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
    

def visualize_predictions_with_labels(image, predictions, confidence_scores, ground_truth, labels, slice_idx):
    """
    Visualize predictions (TP, FP, IGNORED) and ground truth boxes on one axial slice.

    Args:
        image (ndarray): 3D array (depth x height x width), the original image.
        predictions (list/ndarray): Predicted boxes [zmin, xmin, ymin, zmax, xmax, ymax].
        confidence_scores (list/ndarray): Confidence scores per prediction.
        ground_truth (list/ndarray): GT boxes [zmin, xmin, ymin, zmax, xmax, ymax].
        labels (list): Labels for predictions ("TP", "FP", "IGNORED").
        slice_idx (int): Index of the slice to visualize.
    """
    plt.figure(figsize=(8, 8))
    plt.imshow(image[slice_idx], cmap='gray')
    plt.title(f"Slice {slice_idx}")

    # Color mapping for predictions
    color_map = {"TP": "lime", "FP": "red", "IGNORED": "yellow"}

    # Plot predictions with confidence
    for bbox, conf, label in zip(predictions, confidence_scores, labels):
        zmin, xmin, ymin, zmax, xmax, ymax = bbox
        if zmin <= slice_idx <= zmax:  # only show if overlaps current slice
            rect = patches.Rectangle(
                (ymin, xmin),  # bottom-left corner (flip y,x)
                ymax - ymin,   # width
                xmax - xmin,   # height
                linewidth=2, edgecolor=color_map[label], facecolor='none'
            )
            plt.gca().add_patch(rect)

            # optional: confidence text
            # plt.text(
            #     ymin, xmin - 5, f"{conf:.2f} ({label})",
            #     color=color_map[label], fontsize=8,
            #     bbox=dict(facecolor='black', alpha=0.5, edgecolor='none')
            # )

    # Plot ground truth boxes (dashed green)
    for bbox in ground_truth:
        zmin, xmin, ymin, zmax, xmax, ymax = bbox
        if zmin <= slice_idx <= zmax:
            rect = patches.Rectangle(
                (ymin, xmin),
                ymax - ymin,
                xmax - xmin,
                linewidth=2, edgecolor='green', facecolor='none', linestyle='--'
            )
            plt.gca().add_patch(rect)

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


from scipy.ndimage import binary_closing, binary_opening, label
def segment_bone_from_ct(ct_image: np.ndarray, 
                         bone_threshold: int = 150, 
                         # ) -> np.ndarray:
                        min_size: int = 1000) -> np.ndarray:
    """
    Segment bone structures from a CT volume using thresholding + cleanup.

    Args:
        ct_image (np.ndarray): 3D CT image in Hounsfield Units (HU).
        bone_threshold (int): HU cutoff to identify bone (default=150).
        min_size (int): Minimum voxel count to keep (removes small specks).

    Returns:
        np.ndarray: Binary mask of segmented bone (1 = bone, 0 = background).
    """
    # Step 1: Thresholding
    bone_mask = ct_image > bone_threshold

    # Step 2: Morphological cleanup
    bone_mask = binary_closing(bone_mask, structure=np.ones((3, 3, 3)))
    bone_mask = binary_opening(bone_mask, structure=np.ones((3, 3,3)))
    
    # # Step 3: Connected component analysis
    # labeled, num = label(bone_mask)
    # bone_mask_clean = np.zeros_like(bone_mask, dtype=bool)

    # for i in range(1, num + 1):
    #     component = (labeled == i)
    #     if component.sum() > min_size:
    #         bone_mask_clean |= component
            
    return bone_mask.astype(np.uint8)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
step_num = 0.1
src_sensitivity = []

times = []

root_data = r'D:\Fracture_dataset\PENGWIN'
list_ids = os.listdir(join(root_data,'train_images' ))
# validation_ids = list_ids[0:5]
testing_ids = list_ids[0:10]
bone = False
# addr = r'\\192.168.10.21\home\fracture_experiment\new_experiment\wide_shrink_v2'; resize_image = 0.5
addr = r'\\192.168.10.21\home\fracture_experiment\new_experiment\iso_50_ukai_shirink_v2'; resize_image = 0.5; is_iso = True #upadate 20251010
path_i =join(addr, 'last_shift80_voipad_0.7_0-10_withoutnms.pkl')
with open(path_i, 'rb') as f:
    cc = pickle.load(f)
multi_classifications_ = [np.array(i).astype(np.float16) for i in cc['confidences']]
multi_bboxes_ = [np.array(i).astype(np.float16) for i in cc['bbox']]
multi_time_  =  [np.array(i).astype(np.float16) for i in cc['time']]
# multi_gt_bboxes_ = [np.array(i).astype(np.float16) for i in  cc['gt']]
multi_gt_bboxes_ = []
multi_classifications = []; multi_bboxes_cor = []; multi_bboxes_cen = [];


for it, ids in enumerate(testing_ids):
# for it in range(9,12):
    print(it)
    # it = 0; ids = testing_ids[it]
    ids = ids[:-4]  # remove .mha
    org_volume = io.imread(join(root_data,'train_images', ids + '.mha'), plugin='simpleitk')
    body_mask = np.load(join(root_data,'train_bodymask',  ids+'_body_mask_n_time.npz'))['body_mask']
    gt_bbx = load_jsonnya(join(root_data, 'train_boxes', ids + '.json')) #corner
    
    #new update 2025/10/10- > isotropic
    if is_iso:
        shp = np.array(org_volume.shape)
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data,'train_images', ids + '.mha'))
        print(voxel_spacing)
        voxel_spacing = np.roll(voxel_spacing, 1); #x,y,z --> z,x,y
        vs_iso_xy = [voxel_spacing[1], voxel_spacing[1], voxel_spacing[1]]
        shp = np.array([int(np.round(voxel_spacing[0]*shp[0]/voxel_spacing[1])), shp[1], shp[2]]) # target voxel_spacing[0],  #x,y,z --> z,x,y
    else:
        shp = np.array(org_volume.shape)
    
    if resize_image:
        z, y, x = (shp * resize_image).astype(int)
        org_volume, gt_bbx =  resize_ct_and_boxes_to_target(org_volume, gt_bbx, target_shape = (z, y, x))
        body_mask = resize(body_mask,  (z, y, x), order=1, mode='edge', anti_aliasing=True, preserve_range=True)
        body_mask = np.round(body_mask)
        
        # if bone:
        #     bone_area = segment_bone_from_ct(org_volume)
            
        
    multi_gt_bboxes_.append(gt_bbx)
    
    z, x, y = np.array(org_volume.shape)
    t = time.time()
    
    s = multi_classifications_[it]>0.9
    p_classifications = multi_classifications_[it][s]
    p_bboxes = multi_bboxes_[it][s]
    #  small boxes removal
    # small_size = 7 #->. px
    # print(f'px: {int(round(small_size/voxel_spacing[0]))}')
    # small_size = int(round(small_size/voxel_spacing[0]))
    p_bboxes, p_classifications = remove_small_boxes(p_bboxes, p_classifications, min_size=3)
    # p_bboxes, p_classifications = remove_large_boxes(p_bboxes, p_classifications, max_size=30)
    # multi organ removal & body
    
    # p_bboxes, keep_i = eliminate_clip_boxes_to_im(p_bboxes, (z, x, y)); p_classifications = p_classifications[keep_i]

    ss = []
    for ik, bbi in  enumerate(p_bboxes):
        zz = z-1 if round(bbi[0])>z-1 else round(bbi[0])
        xx = x-1 if round(bbi[1])>x-1 else round(bbi[1])
        yy = y-1 if round(bbi[2])>y-1 else round(bbi[2])
        
        # if org_mask[zz, xx, yy] == 1:
        # if bone:
        #     if body_mask[zz, xx, yy] == 1 and bone_area[zz, xx, yy] == 1:
        #         ss.append(ik)
        # else:
        if body_mask[zz, xx, yy] == 1:
            ss.append(ik)
    ss = np.array(ss)
    p_classifications = p_classifications[ss]
    p_bboxes = p_bboxes[ss]
    
    
    # eps_estimate = auto_tune_eps(p_bboxes, k=2, percentile=10)
    # # eps_estimate = 3
    # print("Estimated eps:", eps_estimate)
    # p_bboxes, p_classifications = remove_n_merge_fp_with_dbscan_v2(p_bboxes, p_classifications, eps=eps_estimate, min_samples=2, merge_mode='outer')    

    #======= calculate mns
    
    bounding_boxes_gpu = torch.tensor(p_bboxes, dtype=torch.float32).cuda().to(device)
    classifications_gpu = torch.tensor(p_classifications, dtype=torch.float32).cuda().to(device)
    keep = nms_3d_optimized_GPU(bounding_boxes_gpu, classifications_gpu, iou_threshold=0.2)
    keep = keep.cpu().numpy()
    bbx_center = p_bboxes[keep]
    confident  = p_classifications[keep]
    
        
    # bbx_center, confident = remove_n_merge_fp_with_dbscan_v2(p_bboxes, p_classifications, eps=3.0, min_samples=2, merge_mode='average') 
    
    
    bounding_boxes_corner = np.array([convert_center_to_corners(bbox) for bbox in bbx_center])
    multi_bboxes_cen.append(bbx_center)
    multi_bboxes_cor.append(bounding_boxes_corner)
    multi_classifications.append(confident)
    times.append(time.time()-t)

    # ===== showing 
    # s = confident>0.9
    # pbbx= bounding_boxes_corner[s]
    # pconf = confident[s]
    
    # ignored_multiboxes = True
    # label_pred = classify_predictions_vs_gt([pbbx], [pconf], [multi_gt_bboxes_[it]], 
    #                                 mode='center', iou_threshold=0.1, ignored_multiboxes=ignored_multiboxes)

    # # org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
    # normalized_volume = do_normalization(org_volume, [-100, 200])
    
    # # gt_bx =  gt_bbx.astype(np.uint16)
    
    # for si in range(1, z , 2):
    #     # visualize_predictions_with_confidence(normalized_volume, pbbx, pconf, multi_gt_bboxes_[it], si)
        
    #     visualize_predictions_with_labels(normalized_volume, pbbx, pconf, gt_bbx, label_pred[0], si)
   
    
    # for bi in gt_bbx:
    #     for si in range(bi[0], bi[3],5):
    #         visualize_predictions_with_confidence(normalized_volume, pbbx, pconf, gt_bbx, si)
    
    # # cc, ss, ff = froc_curve_custom_gpu([bounding_boxes_corner], [confident], [gt_masks], [gt_radii])
    # print(f'sensitiv: {np.max(ss)} - FP {np.max(ff)}')
    # nfp = calculate_fp_due_to_multiple_tp([bounding_boxes_corner], [confident], [gt_masks], [gt_radii])
    # print(nfp)
    
# calculate_fp_due_to_multiple_tp(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
ignored_multiboxes = False
all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_box_custom_gpu_v2(multi_bboxes_cor, 
                                                                                     multi_classifications, 
                                                                                     multi_gt_bboxes_, 
                                                                                     mode='center',  
                                                                                     ignored_multiboxes=ignored_multiboxes)


scores, sens, fpr, precision, recall = froc_and_pr_curve_box_custom_gpu_v2(
    multi_bboxes_cor,
    multi_classifications,
    multi_gt_bboxes_,
    mode='center',
    ignored_multiboxes=True
)

# Ensure recall starts at 0 and ends at 1
recall = np.concatenate(([0.0], recall, [1.0]))
precision = np.concatenate(([precision[0]], precision, [0.0]))

# Interpolation: make precision non-increasing
for i in range(len(precision) - 2, -1, -1):
    precision[i] = max(precision[i], precision[i + 1])

plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Interpolated PR Curve")
plt.grid(True)
plt.show()


# all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_custom_gpu_ignoringFPonTP(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
plt.plot(false_positive_rate, sensitivity)
plt.yticks(np.arange(0, 1.1, 0.1))
plt.xlabel('Number of false positives [/case]', fontsize=12)
plt.ylabel('Sensitivity [%]', fontsize=12)
plt.grid()
plt.pause(0.1)

sen_ukai_v215 = sensitivity.copy()
fls_ukai_v215 = false_positive_rate.copy()

sen_wide = sensitivity.copy()
fls_wide = false_positive_rate.copy()


dst_fps = np.arange(0, max_fps + step_num, step_num)
out_data.append(list(dst_fps))
for i in range(len(dats)):
    dst_sensitivity = np.interp(dst_fps, src_fps[i], src_sensitivity[i])
    out_data.append(list(dst_sensitivity))

outdata = np.array(out_data[1:])
dst_sc_exp_95s_aspp369_fp = dst_fps.copy()
avr_sc_exp_95s_aspp369_fp = np.average(outdata, axis = 0)
arr_sc_exp_95s_aspp369_fp = np.std(outdata, axis = 0)

fig, ax = plt.subplots(1)
ax.plot(fls_ukai_v25, sen_ukai_v25*100, 'k-')
ax.plot(fls_ukai_v210, sen_ukai_v210*100, 'y-')
ax.plot(fls_ukai_v215, sen_ukai_v215*100, 'b-')
ax.set_xlabel('Number of false positives [/case]', fontsize=12)
ax.set_ylabel('Sensitivity [%]', fontsize=12)
ax.legend([ '2-pair, 5%tile','2-pair, 10%tile', '2-pair, 15%tile', '2pair, 10percentile', '3pair, 10percentile', '4pair, 10percentile'],loc="lower right")
plt.yticks(np.arange(0, 110, 10))
# plt.xticks(np.arange(0, 40, 5))
plt.ylim(0,100)
# plt.xlim(0,40)
ax.grid()
fig.set_dpi(160)
plt.show()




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







