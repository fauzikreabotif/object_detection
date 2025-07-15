# -*- coding: utf-8 -*-
"""
Created on Sun Nov 17 06:50:20 2024

@author: rizki
"""

import numpy as np
import os 
from skimage import io
from os.path import join
def froc_curve_multiple(bboxes_list, confidences_list, gt_bboxes_list, iou_threshold=0.1):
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
    all_missed  = []
    for j in range(len(bboxes_list)):
        bboxes = bboxes_list[j]; confidences = confidences_list[j]; gt_bboxes = gt_bboxes_list[j]
    # for bboxes, confidences, gt_bboxes in zip(bboxes_list, confidences_list, gt_bboxes_list): # calculate per case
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
        
        missed_gt_boxes = []
        for gt_idx, gt_box in enumerate(gt_bboxes):
            if matched_gt[gt_idx] == 0:
                missed_gt_boxes.append(gt_box)
        print(missed_gt_boxes)
        
        all_missed.append(missed_gt_boxes)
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

iou_threshold = 0.1
root_data = r'D:\Bleeding_DATA\withouthead'
in_path_list = []
with open('D:\Bleeding_DATA\split_withouthead\group_6.txt', 'r') as fp:
    for line in fp:
        in_path_list.append(line.rstrip('\r\n'))

cc = np.load(r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\bleedingdata\norm_multi_postitive_c05p5_sgd_aug4_e100_5075\test_arealung_dilfill.npz', allow_pickle = True)
confidences_list = cc['confidences']   ;  bboxes_list = cc['bbox'] ; gt_bboxes_list = cc['gt']
all_missed = []
all_detected = []
for idx in range(len(in_path_list)):
    # idx = 0
    ids = in_path_list[idx]
    bboxes = bboxes_list[idx]; confidences = confidences_list[idx]; gt_bboxes = gt_bboxes_list[idx]
    
    org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
    org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
    # gt_masks, gt_radii = create_gt_masks_for_case(org_label)
    # gt_bbx, n_labels = extract_real_center_from_mask(org_label)
    # gt_bbx = np.array(gt_bbx)
    
    
    sorted_indices = confidences.argsort()[::-1]
    bboxes = bboxes[sorted_indices]
    confidences = confidences[sorted_indices]
    
    num_gt = gt_bboxes.shape[0]
    num_pred = bboxes.shape[0]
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
    
    missed_gt = []
    correct_gt = []
    for gt_idx, gt_box in enumerate(gt_bboxes):
        if matched_gt[gt_idx] == 0:
            missed_gt.append(gt_idx)
        else:
            correct_gt.append(gt_idx)
    
    features_miss = []
    for ii in missed_gt:
        mi = gt_bboxes [ii]
        aaa = [mi[3]-mi[0], mi[4]-mi[1], mi[5]-mi[2]]
        c = np.unique(org_label [int(mi[0]):int(mi[3]), int(mi[1]):int(mi[4]), int(mi[2]):int(mi[5])])
        c = c [c!=0]
        aaa.extend([np.min(org_volume[org_label == ii+1]), np.max(org_volume[org_label == ii+1])])
        features_miss.append(aaa)
    
    all_missed.append(features_miss)
    
    features_det = []
    for ii in correct_gt:
        mi = gt_bboxes [ii]
        aaa = [mi[3]-mi[0], mi[4]-mi[1], mi[5]-mi[2]]
        aaa.extend([np.min(org_volume[org_label == ii+1]), np.max(org_volume[org_label == ii+1])])
        features_det.append(aaa)
        
    all_detected.append(features_det)
    
    
    

plt.figure(figsize=(8, 6))

plt.plot(false_positive_rate_1[:1500], sensitivity_1[:1500],  linestyle='-', color='g', label='FROC Curve')

# Label the axes
plt.xlabel('False Positives per Case', fontsize=12)
plt.ylabel('Sensitivity (True Positive Rate)', fontsize=12)
plt.title('FROC Curve', fontsize=14)

# plt.ylim(0,1)
plt.yticks(np.arange(0, 1.1, 0.1))
# plt.xlim(0,100)
plt.xticks(np.arange(0, 25, 5))
# Display grid and legend
plt.grid(True)
plt.legend(['annedet', 'annedet-mix positive+negative', 'osav-non-anchor', 'osav-anchor', 'annedet+mutihead'])
plt.show() 
