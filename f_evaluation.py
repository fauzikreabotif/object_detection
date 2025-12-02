# -*- coding: utf-8 -*-
"""
Created on Tue Sep  9 10:41:34 2025

@author: rizki
"""

import torch
import numpy as np

#=======================   FROC  =================================
#=================================================================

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

def froc_curve_multiple_IOUbased(bboxes_list, confidences_list, gt_bboxes_list, iou_threshold=0.5):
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
