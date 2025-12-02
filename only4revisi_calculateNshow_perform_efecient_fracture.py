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

os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import convert_center_to_corners, remove_small_boxes, nms_3d_optimized_GPU, visualize_labels_and_bboxes_without_original
from f_utilities import get_voxel_spacing_from_mhd, do_normalization, auto_tune_eps, remove_n_merge_fp_with_dbscan_v2, rescale_box_center_size
import json 
       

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
# ==========================================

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


# os.chdir(r'D:\RIZKI\CHIBA\CAMPUS\Bleeding\paper2')
# import FROCextraxExcel
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

root_data = r'D:\Fracture_dataset\PENGWIN'
root_model = r'\\192.168.10.21\home\Fracture_experiment\revisi_thesis\iso125'
root_group = r'D:\Fracture_dataset\PENGWIN\npz_V2\group_list'

folds = [1,2,3,4,5]
val_list = [[], [10], [2], [4], [6], [8]]
test_list = [[], [1,2], [3,4], [5,6], [7,8], [9,10]]
mode_ = 'test'
glist = test_list if mode_ == 'test' else val_list
mark = f'last_shift80_voipad_0.7_{mode_}_withoutnms.pkl'
iso_voxspace = 1.25 # in the revision, we use iso_voxspace and 5 folds
resize_image = 1.0

times = []; src_fps = []; src_sensitivity = []; max_fps = 0
for fi in  folds:
    print(f'==================  fold-{fi}  ==================')
    root_output = join(root_model,mode_+str(fi))
    #load the test list name
    in_path_list = []
    for g in glist[fi]:
        with open(join(root_group, f'group{fi}.txt'), 'r') as fp:
            for line in fp:
                in_path_list.append(line.rstrip('\r\n'))
                
    path_i = join(root_model, f'test{fi}', mark)
    with open(path_i, 'rb') as f:
        cc = pickle.load(f)
    multi_classifications_ = [np.array(i).astype(np.float16) for i in cc['confidences']]
    multi_bboxes_ = [np.array(i).astype(np.float16) for i in cc['bbox']]
    multi_gt_bboxes_ = [np.array(i).astype(np.float16) for i in  cc['gt']]
    
    multi_classifications = []; multi_bboxes_cor = []; multi_bboxes_cen = [];
    gt_masks_all = []; gt_radii_all = []
    for it, ids in enumerate(in_path_list):
    # for it in range(9,12):
        print(it)
        # it = 0; ids = in_path_list[it]
        org_volume = io.imread(join(root_data,'train_images', ids + '.mha'), plugin='simpleitk')
        body_mask = np.load(join(root_data,'train_bodymask',  ids+'_body_mask_n_time.npz'))['body_mask']
        #load GT
        gt_bbx = load_jsonnya(join(root_data, 'train_boxes', ids + '.json')); gt_bbx_ori = gt_bbx.copy()
        #revisi: iso : 1.25
        shp = np.array(org_volume.shape)
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data,'train_images', ids + '.mha')) #[x,y,z]
        print(voxel_spacing)
        voxel_spacing = np.roll(voxel_spacing, 1); #x,y,z --> z,x,y
        shp = np.array([int(np.round(voxel_spacing[0]*shp[0]/iso_voxspace)), int(np.round(voxel_spacing[1]*shp[1]/iso_voxspace)), int(np.round(voxel_spacing[2]*shp[2]/iso_voxspace))]) # target voxel_spacing[0],  #x,y,z --> z,x,y
        
        z, x, y = shp
        org_volume, gt_bbx =  resize_ct_and_boxes_to_target(org_volume, gt_bbx, target_shape = (z, x, y))
        body_mask = resize(body_mask,  (z, x, y), order=1, mode='edge', anti_aliasing=True, preserve_range=True)
        body_mask = np.round(body_mask)
        gt_bbx = np.array(gt_bbx)
        
        
        t = time.time()
        
        s = multi_classifications_[it]>0.9
        p_classifications = multi_classifications_[it][s]
        p_bboxes = multi_bboxes_[it][s]
        
        p_bboxes, p_classifications = remove_small_boxes(p_bboxes, p_classifications, min_size=5)
        # multi organ removal & body
        ss = []
        for ik, bbi in  enumerate(p_bboxes):
            bbi = np.round(bbi).astype(np.int32)
            zz, xx, yy = bbi[:3]
            try:
                if body_mask[zz, xx, yy] == 1:
            # if org_mask[zz, xx, yy] == 1 and multi_mask[zz, xx, yy] == 0  :
                    ss.append(ik)
            except: #if outside of the image
                continue
        ss = np.array(ss)
        confident = p_classifications[ss]
        bbx_center = p_bboxes[ss]
        
        # eps_estimate = auto_tune_eps(bbx_center, k=2, percentile=10)
        # # eps_estimate = 3
        # print("Estimated eps:", eps_estimate)
        # bbx_center, confident = remove_n_merge_fp_with_dbscan_v2(bbx_center, confident, eps=eps_estimate, min_samples=2, merge_mode='outer') 
        #======= calculate mns
        
        bounding_boxes_gpu = torch.tensor(bbx_center, dtype=torch.float32).cuda().to(device)
        classifications_gpu = torch.tensor(confident, dtype=torch.float32).cuda().to(device)
        keep = nms_3d_optimized_GPU(bounding_boxes_gpu, classifications_gpu, iou_threshold=0.1)
        keep = keep.cpu().numpy()
        bbx_center = bbx_center[keep]
        confident  = confident[keep]
        # bbx_center = p_bboxes.copy()
        # confident  = p_classifications.copy()
        # =========
        
        
        bounding_boxes_corner = np.array([convert_center_to_corners(bbox) for bbox in bbx_center])
        multi_bboxes_cen.append(bbx_center)
        multi_bboxes_cor.append(bounding_boxes_corner)
        multi_classifications.append(confident)
        times.append(time.time()-t)
        
        # ===== showing 
        
        # label_pred = classify_predictions_vs_gt([bounding_boxes_corner], [confident], [gt_bbx], 
        #                                 mode='center', iou_threshold=0.1, ignored_multiboxes=True)  
        # org_label = io.imread(join(root_data,'train_labels', ids + '.mha'), plugin='simpleitk')
        
        # bb_ = rescale_box_center_size(bbx_center, shp , org_label.shape)
        # bb_ = np.array([convert_center_to_corners(bbox) for bbox in bb_])
        
        # label_p = np.array(label_pred[0])
        # GT_boxs = gt_bbx_ori.copy()
        # TP_boxs = bb_[label_p == 'TP']
        # FP_boxs = bb_[label_p == 'FP']
        
        # # check_bounding_box(org_label, GT_boxs, TP_boxs, FP_boxs)  
        
        # # TP_boxs = [[0,0,0,0,0,0]];FP_boxs = [[0,0,0,0,0,0]]
        # visualize_labels_and_bboxes_without_original(org_label, GT_boxs, TP_boxs, FP_boxs)

        
    # calculate_fp_due_to_multiple_tp(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
    ignored_multiboxes = False
    all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_box_custom_gpu_v2(multi_bboxes_cor, 
                                                                                         multi_classifications, 
                                                                                         multi_gt_bboxes_, 
                                                                                         mode='center',  
                                                                                         ignored_multiboxes=ignored_multiboxes)
    
        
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

step_num = 0.1; out_data = []
dst_fps = np.arange(0, max_fps + step_num, step_num)
out_data.append(list(dst_fps))
for i in range(len(folds)):
    dst_sensitivity = np.interp(dst_fps, src_fps[i], src_sensitivity[i])
    out_data.append(list(dst_sensitivity))

outdata = np.array(out_data[1:])
dst_sc_exp_125_s803 = dst_fps.copy()
avr_sc_exp_125_s803 = np.average(outdata, axis = 0)
arr_sc_exp_125_s803 = np.std(outdata, axis = 0)



fig, ax = plt.subplots(1)
# ax.plot(dst_fps_val1, avr_v1, 'r-')
# ax.plot(dst_sc_exp_125_s48, avr_sc_exp_125_s48*100, 'k-')
ax.plot(dst_sc_exp_125_s803, avr_sc_exp_125_s803*100, 'b-')
# ax.plot(dst_sc_exp_150_s48, avr_sc_exp_150_s48*100, 'g-')
# ax.plot(dst_sc_exp_150_s80, avr_sc_exp_150_s80*100, 'm-')


ax.set_xlabel('Number of false positives [/case]', fontsize=12)
ax.set_ylabel('Sensitivity [%]', fontsize=12)
ax.legend([ 'voi_sise_125_s48 ', 'voi_sise_125_s80', 'voi_sise_150_s48 ',  'voi_sise_150_s80 '],loc="lower right")
plt.yticks(np.arange(0, 110, 10))
plt.xticks(np.arange(0, 200, 20))
plt.ylim(0,100)
plt.xlim(0,200)
ax.grid()
fig.set_dpi(160)
plt.show()


