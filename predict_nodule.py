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

import SimpleITK as sitk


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

def reverse_grid_to_normalized_bbox(position, classification, grid_size=12, thres=0.5):
    """
    Reverse from grid predictions to normalized bounding boxes.
    
    Args:
        position: Tensor of size (grid_size, grid_size, grid_size, 6) for position regression.
        classification: Tensor of size (grid_size, grid_size, grid_size, 1) for classification.
        grid_size: Number of cells in each dimension (e.g., 12 for a 12x12x12 grid).
        thres: Threshold for classification confidence.
        
    Returns:
        List of tuples: Each tuple contains normalized bounding box coordinates (center_z, center_y, center_x, depth, height, width).
        List of confidences for each bounding box.
    """
    norm_bboxes = []
    confidents = []
    
    # Loop through the grid cells
    for z in range(grid_size):
        for y in range(grid_size):
            for x in range(grid_size):
                # Check if the grid cell contains an object
                if classification[z, y, x] > thres:
                    # Extract the position and size from position
                    center_z, center_y, center_x, depth, height, width = position[z, y, x]
                    
                    # Convert grid cell indices to normalized center coordinates
                    norm_center_z = (z + center_z) / grid_size
                    norm_center_y = (y + center_y) / grid_size
                    norm_center_x = (x + center_x) / grid_size
                    
                    # Append the normalized bounding box
                    norm_bboxes.append((norm_center_z, norm_center_y, norm_center_x, depth, height, width))
                    confidents.append(classification[z, y, x])
    
    return norm_bboxes, confidents


def extract_bounding_boxes_from_mask(labeled_mask):
    """
    Extract bounding boxes from a 3D binary mask.
    
    Args:
        labeled_mask (np.ndarray): A 3D labeled mask where non-zero values represent the region of interest.
        
    Returns:
        List of tuples: Each tuple contains (zmin, ymin, xmin, zmax, ymax, xmax) for a bounding box.
    """
    nnn = np.unique(labeled_mask)
    x_non_zero = nnn[nnn != 0]  # Ignoring the background

    # Find bounding boxes for each connected component
    bounding_boxes = []
    for i in x_non_zero:
        component_mask = (labeled_mask == i)
        slices = find_objects(component_mask)
        
        for sl in slices:
            # Get the bounding box coordinates in (z, y, x) order
            zmin, zmax = sl[0].start, sl[0].stop
            ymin, ymax = sl[1].start, sl[1].stop
            xmin, xmax = sl[2].start, sl[2].stop
            
            bounding_boxes.append((zmin, ymin, xmin, zmax, ymax, xmax))
    
    return bounding_boxes

def reverse_normalized_bbox_to_real_bbox(norm_bboxes, mask_shape):
    """
    Convert normalized bounding boxes back to real bounding boxes.
    
    Args:
        norm_bboxes (list): List of normalized bounding boxes (center_z, center_y, center_x, depth, height, width).
        mask_shape (tuple): The shape of the mask (depth, height, width).
        
    Returns:
        List of tuples: Each tuple contains real-world bounding box coordinates (zmin, ymin, xmin, zmax, ymax, xmax).
    """
    real_bboxes = []
    D, H, W = mask_shape
    # n = 4
    for bbox in norm_bboxes:
        center_z, center_y, center_x, depth, height, width = bbox
        
        # Convert center and size to real-world coordinates
        real_center_z = center_z * D
        real_center_y = center_y * H
        real_center_x = center_x * W
        real_depth = depth * D
        real_height = height * H
        real_width = width * W
        
        # Calculate the real bounding box coordinates
        zmin = real_center_z - real_depth / 2
        ymin = real_center_y - real_height / 2
        xmin = real_center_x - real_width / 2
        zmax = real_center_z + real_depth / 2
        ymax = real_center_y + real_height / 2
        xmax = real_center_x + real_width / 2
        
        # Append the real-world bounding box
        real_bboxes.append((zmin, ymin, xmin, zmax, ymax, xmax))
        # real_bboxes.append((zmin-n, ymin-n, xmin-n, zmax-n, ymax-n, xmax-n))
        
    return real_bboxes

def compute_iou(box1, box2):
    """Calculate Intersection over Union (IoU) for two 3D bounding boxes."""
    # Compute the coordinates of the intersection box
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    z1 = max(box1[2], box2[2])
    x2 = min(box1[3], box2[3])
    y2 = min(box1[4], box2[4])
    z2 = min(box1[5], box2[5])

    # Compute the area of intersection
    inter_volume = max(0, x2 - x1 + 1) * max(0, y2 - y1 + 1) * max(0, z2 - z1 + 1)

    # Compute the volume of both bounding boxes
    box1_volume = (box1[3] - box1[0] + 1) * (box1[4] - box1[1] + 1) * (box1[5] - box1[2] + 1)
    box2_volume = (box2[3] - box2[0] + 1) * (box2[4] - box2[1] + 1) * (box2[5] - box2[2] + 1)

    # Compute the Intersection over Union
    iou = inter_volume / float(box1_volume + box2_volume - inter_volume)
    return iou

def nms_3d(bboxes, confidences, iou_threshold=0.5):
    """
    Perform Non-Maximum Suppression (NMS) on 3D bounding boxes.
    
    Args:
        bboxes: List of bounding boxes [xmin, ymin, zmin, xmax, ymax, zmax].
        confidences: List of confidence scores corresponding to the bounding boxes.
        iou_threshold: IoU threshold for suppressing overlapping boxes.
    
    Returns:
        List of indices of the bounding boxes to keep.
    """
    if len(bboxes) == 0:
        return []

    # Sort by confidence score
    sorted_indices = np.argsort(confidences)[::-1]

    keep = []
    while sorted_indices.size > 0:
        # Get the index of the bbox with the highest confidence
        current_index = sorted_indices[0]
        keep.append(current_index)

        # Calculate IoU of this box with the rest
        rest_indices = sorted_indices[1:]
        ious = np.array([compute_iou(bboxes[current_index], bboxes[i]) for i in rest_indices])

        # Filter out boxes with IoU above the threshold
        sorted_indices = np.delete(sorted_indices, np.where(ious > iou_threshold)[0] + 1)

        # Remove the current box
        sorted_indices = np.delete(sorted_indices, 0)

    return keep

def compute_metrics(pred_boxes, true_boxes, iou_threshold=0.5):
    """Compute precision, recall, and F1 score."""
    TP, FP, FN = 0, 0, 0  # True Positives, False Positives, False Negatives
    
    matched_true_boxes = []  # Keep track of which true boxes are matched

    for pred_box in pred_boxes:
        matched = False
        for true_box in true_boxes:
            if true_box in matched_true_boxes:
                continue  # Skip if this true box has already been matched
            
            iou = compute_iou(pred_box, true_box)
            if iou >= iou_threshold:
                matched = True
                matched_true_boxes.append(true_box)  # Mark this true box as matched
                break

        if matched:
            TP += 1
        else:
            FP += 1

    # Any remaining true boxes that didn't have a match are false negatives
    FN = len(true_boxes) - len(matched_true_boxes)  # Only unmatched true boxes are FN

    # Optionally, you can compute precision, recall, and F1 score:
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"TP: {TP} , FP: {FP}, FN: {FN}")
    # print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1_score:.4f}")
    
    return precision, recall, f1_score


def normalize_bounding_box_center(bbox, mask_shape):
    """
    Normalize a bounding box based on the mask dimensions.
    
    Args:
        bbox (tuple): The bounding box coordinates (zmin, ymin, xmin, zmax, ymax, xmax).
        mask_shape (tuple): The shape of the mask (depth, height, width).
        
    Returns:
        Tuple: Normalized bounding box coordinates (center_z, center_y, center_x, depth, height, width).
    """
    zmin, ymin, xmin, zmax, ymax, xmax = bbox
    D, H, W = mask_shape
    
    # Calculate the center and size in (z, y, x) order
    center_z = (zmin + zmax) / 2 / D
    center_y = (ymin + ymax) / 2 / H
    center_x = (xmin + xmax) / 2 / W
    depth = (zmax - zmin) / D
    height = (ymax - ymin) / H
    width = (xmax - xmin) / W
    
    return center_z, center_y, center_x, depth, height, width

def get_normalized_bounding_boxes_center(mask):
    """
    Extract and normalize bounding boxes from a 3D labeled mask.
    
    Args:
        mask (np.ndarray): A 3D labeled mask where non-zero values represent the region of interest.
        
    Returns:
        List of tuples: Each tuple contains normalized bounding box coordinates (center_z, center_y, center_x, depth, height, width).
    """
    bounding_boxes = extract_bounding_boxes_from_mask(mask)
    mask_shape = mask.shape
    
    normalized_bboxes = [normalize_bounding_box_center(bbox, mask_shape) for bbox in bounding_boxes]
    
    return normalized_bboxes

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

def grid_to_normalized_bboxes_center(grid_predictions, grid_confiences, grid_size, img_size):
    """
    Convert grid-based predictions to normalized bounding boxes, including confidence.
    
    Args:
        grid_predictions (torch.Tensor): The output of the model, size (S, S, S, 7),
                                         where the last dimension represents (x, y, z, w, h, d, confidence).
        grid_size (tuple): Size of the grid (SxSxS).
        img_size (tuple): Size of the original image (DxHxW).

    Returns:
        normalized_bboxes: List of normalized bounding boxes [(x_center, y_center, z_center, w, h, d, confidence)].
    """
    S, S, S = grid_size
    D, H, W = img_size

    normalized_bboxes = []
    confidences = []
    for x in range(S):
        for y in range(S):
            for z in range(S):
                # Get the prediction for the current grid cell
                bbox_pred = grid_predictions[x, y, z]
                # Extract (x_center, y_center, z_center, width, height, depth, confidence)
                
                x_center, y_center, z_center, w, h, d = bbox_pred.tolist()
                # Convert to normalized coordinates and include confidence
                normalized_bboxes.append([
                    (x + x_center) / S,  # Normalize to [0, 1] in x-direction
                    (y + y_center) / S,  # Normalize to [0, 1] in y-direction
                    (z + z_center) / S,  # Normalize to [0, 1] in z-direction
                    w / S,  # Normalize width
                    h / S,  # Normalize height
                    d / S,  # Normalize depth
                ])
                
                confidences.append(grid_confiences[x, y, z])
    return normalized_bboxes, confidences


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

def plot_3d_mask_and_bboxes(mask, bboxes_coords):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    
    # Plot the 3D mask (binary array with 1 for mask, 0 for no mask)
    ax.voxels(mask, facecolors='cyan', edgecolor=None, alpha=0.3)

    # Loop through each bounding box
    for bbox_coords in bboxes_coords:
        xmin, ymin, zmin, xmax, ymax, zmax = bbox_coords
        
        # Vertices of the bounding box
        corners = np.array([[xmin, ymin, zmin],
                            [xmin, ymin, zmax],
                            [xmin, ymax, zmin],
                            [xmin, ymax, zmax],
                            [xmax, ymin, zmin],
                            [xmax, ymin, zmax],
                            [xmax, ymax, zmin],
                            [xmax, ymax, zmax]])
        
        # Define the 6 faces of the bounding box
        faces = [[corners[j] for j in [0, 1, 3, 2]],
                 [corners[j] for j in [4, 5, 7, 6]],
                 [corners[j] for j in [0, 1, 5, 4]],
                 [corners[j] for j in [2, 3, 7, 6]],
                 [corners[j] for j in [0, 2, 6, 4]],
                 [corners[j] for j in [1, 3, 7, 5]]]
        
        # Plot the bounding box
        ax.add_collection3d(Poly3DCollection(faces, facecolors='orange', linewidths=1, edgecolors='r', alpha=.25))

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    plt.show()

os.chdir(r'D:\Repositories\yoloDet')
# os.chdir('/mnt/d/Repositories/yoloDet')
import model_scratch
import data_augmentation

root_data = r'D:\tmp\lung_cad_npz_data\LungCT_1mm_180913'
root_output = r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\n_c05p5_adam_fix'
voi_size = 96
half_width = int(voi_size*0.5)# // 2
grid_size = 12
in_value_range = [[-1000,0]]
thres = 0.9


in_channel_num = n_ch = len(in_value_range)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model_scratch.Model(in_channel_num).to(device)
model.load_state_dict(torch.load(join(root_output, "best_model.pth")))
model.eval()

'''  predict on the npz trainimg'''
root_npz = r'D:\tmp\lung_cad_npz_data'
data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
data_tmp = data_tmp[:,np.newaxis,...]
gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
gt_tmp = gt_tmp[:,np.newaxis,...]

data_tmp, gt_tmp = data_augmentation.get_data(data_tmp,
                                gt_tmp,
                                voi_size = voi_size,
                                augmentation_num = 0,
                                shuffle=False)
dimentions = []
for ik  in range(200):
    # ik = 0
    real_bbx = extract_bounding_boxes_from_mask(gt_tmp[ik][0]) # extract real box
    normalized_center = [normalize_bounding_box_center(bbox, (96,96,96)) for bbox in real_bbx]

    with torch.no_grad():
        patch = torch.from_numpy(data_tmp[ik])
        classification_output, position_output  = model(patch.unsqueeze(0).to(device,dtype=torch.float))
        position_output = position_output[0].cpu().numpy().squeeze()
        classification_output = classification_output[0].cpu().numpy().squeeze()
        # print(classification_output[6,6,6])
        # reverse process 
    position_output = np.transpose(position_output, (1, 2, 3, 0))  # New shape: (12, 12, 12, 6)
    normalized_center_hasil,confi_hasil = grid_to_normalized_bboxes_center(position_output, classification_output, (12,12,12), (96,96,96))
    
    confi_hasil = np.array(confi_hasil);normalized_center_hasil = np.array(normalized_center_hasil) 
    normalized_center_hasil = normalized_center_hasil[confi_hasil>thres,:]
    confi_hasil = confi_hasil[confi_hasil>thres]

    real_bbx_hasil = reverse_normalized_bbox_to_real_bbox(list(normalized_center_hasil), mask_shape=(96,96,96))
    
plot_3d_mask_and_bboxes(gt_tmp[ik][0]>0, real_bbx_hasil)

#load the test list name
in_path_list = []
with open(join(root_data, 'LungCT_1mm_180913_test_LIDC_list.txt'), 'r') as fp:
    for line in fp:
        in_path_list.append(line.rstrip('\r\n'))

precisions = []; recalls =[]; f1_scores = []
for i, ids in enumerate(in_path_list):
    # i = 0; ids = in_path_list[i]
    org_volume = io.imread(join(root_data, ids, 'original_iso1.0.mhd'), plugin='simpleitk')
    org_mask = io.imread(join(root_data, ids, 'lung_mask_iso1.0.mhd'), plugin='simpleitk')
    org_label = io.imread(join(root_data, ids, 'answer_iso1.0.mhd'), plugin='simpleitk')
    voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'original_iso1.0.mhd'))
    
    gt_bbx = extract_bounding_boxes_from_mask(org_label) 
    
    z, x, y = np.array(org_volume.shape)
    
    normalized_volume = np.empty([0, z, x, y])
    for nch in range(n_ch):#we add a function for multi-channel input. 
        tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch])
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
    bounding_boxes = []
    classifications = []
    
    for iv, (istart, patch) in enumerate(zip(start_pos_s,test_data)):
        # iv = 125; patch = test_data[iv]; istart = start_pos_s[iv]
        with torch.no_grad():
            classification_output, position_output  = model(patch.unsqueeze(0).to(device,dtype=torch.float))
            # Post-process predictions
            position_output = position_output[0].cpu().numpy().squeeze()
            classification_output = classification_output[0].cpu().numpy().squeeze()
        
        position_output = np.transpose(position_output, (1, 2, 3, 0))  # New shape: (12, 12, 12, 6)
        if np.max(classification_output)<=thres:
            continue
        
        normalized_bboxes_hasil,convs = reverse_grid_to_normalized_bbox(position_output, classification_output, grid_size=grid_size, thres = thres)
        real_bbx_hasil = reverse_normalized_bbox_to_real_bbox(normalized_bboxes_hasil, mask_shape=(voi_size, voi_size, voi_size))
        #calculate in real world
        bounding_boxes += [[irrb[0]+istart[0], irrb[1]+istart[1], irrb[2]+istart[2], 
                            irrb[3]+istart[0], irrb[4]+istart[1], irrb[5]+istart[2]] for irrb in real_bbx_hasil]
        classifications += [irrc for irrc in convs]
    
    nms_indices = nms_3d(bounding_boxes, classifications, iou_threshold=0.2)
    
    # Filter the bounding boxes and classifications to only keep the ones after NMS
    bounding_boxes_nms = [bounding_boxes[i] for i in nms_indices]
    classifications_nms = [classifications[i] for i in nms_indices]

    precision, recall, f1_score = compute_metrics(bounding_boxes_nms, gt_bbx, iou_threshold=0.001)

    precisions.append(precision); recalls.append(recall); f1_scores.append(f1_score)
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    












