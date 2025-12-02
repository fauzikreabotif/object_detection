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
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from scipy.ndimage import zoom


# ==========================================
os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import get_voxel_spacing_from_mhd, convert_center_to_corners, do_normalization, remove_small_boxes, convert_corners_to_center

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


def rescale_box_center_size(boxes, original_shape, new_shape):
    """
    Rescale box centers and sizes when the image is zoomed or shrunk.

    Parameters:
        boxes (ndarray): shape (N, 6), each box as (cz, cx, cy, dz, dx, dy).
        original_shape (array-like): (D, H, W) of the original image.
        new_shape (array-like): (D, H, W) of the resized image.

    Returns:
        ndarray: rescaled boxes, shape (N, 6).
    """
    original_shape = np.array(original_shape, dtype=np.float32)
    new_shape = np.array(new_shape, dtype=np.float32)

    scale_factors = new_shape / original_shape  # (D, H, W)

    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes[None, :]  # make it (1,6)

    centers = boxes[:, :3] * scale_factors  # rescale (cz, cx, cy)
    sizes = boxes[:, 3:] * scale_factors    # rescale (dz, dx, dy)

    return np.hstack([centers, sizes])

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

def extract_patch(Y, center, patch_size=(10, 10, 10), pad_value = -1000):
    """
    Extract a 3D patch from volume Y with zero padding if patch goes outside.
    
    Args:
        Y (ndarray): 3D array, shape (D, H, W)
        center (tuple): (z, y, x) center of the patch
        patch_size (tuple): (d, h, w) size of the patch
    
    Returns:
        patch (ndarray): extracted patch of shape patch_size
    """
    D, H, W = Y.shape
    d, h, w = patch_size
    cz, cy, cx = center
    
    # half sizes
    dz, hy, wx = d // 2, h // 2, w // 2
    
    # output patch initialized with zeros
    patch = np.ones((d, h, w), dtype=Y.dtype)*pad_value
    
    # ranges in original volume
    zmin, zmax = cz - dz, cz + dz
    ymin, ymax = cy - hy, cy + hy
    xmin, xmax = cx - wx, cx + wx
    
    # clip ranges to stay inside Y
    zmin_src, zmax_src = max(zmin, 0), min(zmax, D)
    ymin_src, ymax_src = max(ymin, 0), min(ymax, H)
    xmin_src, xmax_src = max(xmin, 0), min(xmax, W)
    
    # destination indices in patch
    zmin_dst, zmax_dst = zmin_src - zmin, zmax_src - zmin
    ymin_dst, ymax_dst = ymin_src - ymin, ymax_src - ymin
    xmin_dst, xmax_dst = xmin_src - xmin, xmax_src - xmin
    
    # copy overlap
    patch[zmin_dst:zmax_dst, ymin_dst:ymax_dst, xmin_dst:xmax_dst] = \
        Y[zmin_src:zmax_src, ymin_src:ymax_src, xmin_src:xmax_src]
    
    return patch

def extract_patch_fromboxcenter(Y, bbx_center , out_size=(32, 32, 32), pad_value=-1000):
    """
    Extract a 3D VOI from volume Y with given center and bbox size,
    then resize it to a fixed output size.

    Args:
        Y (ndarray): 3D array, shape (D, H, W)
        center (tuple): (z, y, x) center of the patch
        bbox_size (tuple): (d, h, w) physical size of the cropped VOI
        out_size (tuple): final resized size (dz, dy, dx)
        pad_value (int/float): value used for padding outside volume

    Returns:
        patch (ndarray): extracted & resized patch of shape out_size
    """
    D, H, W = Y.shape
    cz, cy, cx, d, h, w = bbx_center

    # half sizes
    dz, hy, wx = d // 2, h // 2, w // 2

    # output patch initialized with pad_value
    patch = np.ones((d, h, w), dtype=Y.dtype) * pad_value

    # ranges in original volume
    zmin, zmax = cz - dz, cz + dz
    ymin, ymax = cy - hy, cy + hy
    xmin, xmax = cx - wx, cx + wx

    # clip ranges to stay inside Y
    zmin_src, zmax_src = max(zmin, 0), min(zmax, D)
    ymin_src, ymax_src = max(ymin, 0), min(ymax, H)
    xmin_src, xmax_src = max(xmin, 0), min(xmax, W)

    # destination indices in patch
    zmin_dst, zmax_dst = zmin_src - zmin, zmax_src - zmin
    ymin_dst, ymax_dst = ymin_src - ymin, ymax_src - ymin
    xmin_dst, xmax_dst = xmin_src - xmin, xmax_src - xmin

    # copy overlap from source to patch
    patch[zmin_dst:zmax_dst, ymin_dst:ymax_dst, xmin_dst:xmax_dst] = \
        Y[zmin_src:zmax_src, ymin_src:ymax_src, xmin_src:xmax_src]

    # resize patch to fixed out_size
    zoom_factors = [out_size[0] / patch.shape[0],
                    out_size[1] / patch.shape[1],
                    out_size[2] / patch.shape[2]]
    patch_resized = zoom(patch, zoom_factors, order=1)  # order=1 = trilinear interpolation

    return patch_resized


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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

root_data = r'D:\Fracture_dataset\PENGWIN'
root_model = r'\\192.168.10.21\home\Fracture_experiment\revisi_thesis\iso125'
root_group = r'D:\Fracture_dataset\PENGWIN\npz_V2\group_list'

folds = [1,2,3,4,5]
train_list = [[], [3,4,5,6,7,8,9], [1,5,6,7,8,9,10], [1,2,3,7,8,9,10], [1,2,3,4,5,9,10], [1,2,3,4,5,6,7]]
val_list = [[], [10], [2], [4], [6], [8]]
test_list = [[], [1,2], [3,4], [5,6], [7,8], [9,10]]
mode_ = 'val'
if mode_ == 'test':
    glist = test_list 
elif mode_ == 'val': 
    glist = val_list
else:   
    glist = train_list
    
mark = f'last_shift80_voipad_0.7_{mode_}_withoutnms.pkl'
iso_voxspace = 1.25 # in the revision, we use iso_voxspace and 5 folds
resize_image = 1.0

voi_size = 96
# in_value_range =  [1,1800]; out_value_range = [0,1]

times = []; src_fps = []; src_sensitivity = []; max_fps = 0
for fi in  folds:
    print(f'==================  fold-{fi}  ==================')
    root_output = join(root_model, 'test'+str(fi), 'classification_96_48') 
    if not os.path.exists(root_output):
        # Create the folder
        os.makedirs(root_output)
        print(f"Folder created: {root_output}")
    else:
        print(f"Folder already exists: {root_output}")
    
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
    TPS = []; FPS = []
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
    
        voi_corner = np.int16(np.array([convert_center_to_corners(b) for b in bbx_center]))
        
        label_pred = classify_predictions_vs_gt([voi_corner], [confident], [gt_bbx], 
                                       mode='center', iou_threshold=0.01, ignored_multiboxes=True)
        print(f'{label_pred[0].count("TP")}/{len(gt_bbx)} -- FP {label_pred[0].count("FP")}')
           
    
        # # org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        # normalized_volume = do_normalization(org_volume, [-100, 200])
        
        # # gt_bx =  gt_bbx.astype(np.uint16)
        
        # for si in range(1, z , 2):
        #     # visualize_predictions_with_confidence(normalized_volume, pbbx, pconf, multi_gt_bboxes_[it], si)
            
        #     visualize_predictions_with_labels(normalized_volume, voi_corner, confident, gt_bbx, label_pred[0], si)
            
            
        ''' ==== extract the TP FP in npz file '''
        gt_bbx_cent = np.int16(np.round(np.array([np.array(convert_corners_to_center(b)) for b in gt_bbx])))
    
        for gi in gt_bbx_cent:
            # img_tp = extract_patch(org_volume, np.int16(gi[:3]), patch_size=(voi_size, voi_size, voi_size), pad_value = -1000)
            img_tp = extract_patch_fromboxcenter(org_volume, gi , out_size=(voi_size, voi_size, voi_size), pad_value=-1000)
            TPS.append(img_tp)
            
        # Save all TP from pred(TP&ignored) coordinate 
        tp = np.where((np.array(label_pred[0]) == 'TP') | (np.array(label_pred[0]) == 'IGNORED'))[0]
        tp_cen = np.int16(np.round(bbx_center[tp]))
        for gi in tp_cen:
            # img_tp = extract_patch(org_volume, np.int16(gi[:3]), patch_size=(voi_size, voi_size, voi_size), pad_value = -1000)
            img_tp = extract_patch_fromboxcenter(org_volume, gi , out_size=(voi_size, voi_size, voi_size), pad_value=-1000)
            TPS.append(img_tp)
            
        
        # Save all FP from pred(FP) coordinate 
        fp = np.where(np.array(label_pred[0])=='FP')[0]
        fp_cen = np.int16(np.round(bbx_center[fp]))
        for gi in fp_cen:
            # img_tp = extract_patch(org_volume, np.int16(gi[:3]), patch_size=(voi_size, voi_size, voi_size), pad_value = -1000)
            img_tp = extract_patch_fromboxcenter(org_volume, gi , out_size=(voi_size, voi_size, voi_size), pad_value=-1000)
            FPS.append(img_tp)
                
    
    TPS = np.array(TPS)       
    FPS = np.array(FPS)

    np.savez_compressed(
        join(root_output, mode_+ f"_voi{voi_size}_TP_FP.npz"),
        TP=TPS,
        FP=FPS 
    )
     