# -*- coding: utf-8 -*-
"""
Created on Fri Jan 24 10:07:41 2025

@author: rizki
"""

import numpy as np
import os
from os.path import join
from skimage import io
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
from scipy.ndimage import find_objects
import SimpleITK as sitk


from scipy.ndimage import center_of_mass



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
    
    return bounding_boxes

def extract_vois_from_multilabel(segmentation, voi_size=(96, 96, 96)):
    """
    Extract VOIs centered on center of mass of each labeled object in a 3D segmentation.

    Parameters:
        segmentation (ndarray): 3D array with integer labels (0 = background).
        voi_size (tuple): Output size of each VOI (default: 96x96x96)

    Returns:
        voi_list (list): List of extracted VOI arrays.
        center_list (list): List of (z, y, x) center coordinates for each label.
        label_list (list): Corresponding label values.
    """
    assert segmentation.ndim == 3, "Input must be a 3D array"

    labels = np.unique(segmentation)
    labels = labels[labels != 0]  # remove background
    
    gt_bbox_list = []
    # voi_list = []
    # center_list = []
    # label_list = []

    for label in labels:
        mask = (segmentation == label)
        com = center_of_mass(mask)
        com = np.round(com).astype(int)
        zc, yc, xc = com
        dz, dy, dx = voi_size[0]//2, voi_size[1]//2, voi_size[2]//2

        zmin, zmax = zc - dz, zc + dz
        ymin, ymax = yc - dy, yc + dy
        xmin, xmax = xc - dx, xc + dx

        # Handle image borders
        zmin, zmax = max(zmin, 0), min(zmax, segmentation.shape[0])
        ymin, ymax = max(ymin, 0), min(ymax, segmentation.shape[1])
        xmin, xmax = max(xmin, 0), min(xmax, segmentation.shape[2])

        # Create empty VOI and calculate insertion indices
        voi = np.zeros(voi_size, dtype=segmentation.dtype)

        src_z1, src_z2 = zmin, zmax
        src_y1, src_y2 = ymin, ymax
        src_x1, src_x2 = xmin, xmax

        tgt_z1, tgt_z2 = dz - (zc - zmin), dz + (zmax - zc)
        tgt_y1, tgt_y2 = dy - (yc - ymin), dy + (ymax - yc)
        tgt_x1, tgt_x2 = dx - (xc - xmin), dx + (xmax - xc)

        voi[tgt_z1:tgt_z2, tgt_y1:tgt_y2, tgt_x1:tgt_x2] = mask[src_z1:src_z2, src_y1:src_y2, src_x1:src_x2]
        
        gt_bbox = extract_real_center_from_mask(voi)[0]
        gt_bbox_list.append(gt_bbox)
        # voi_list.append(voi)
        # center_list.append((zc, yc, xc))
        # label_list.append(label)
    return gt_bbox_list
    # return voi_list, center_list, label_list


from sklearn.cluster import KMeans

def compute_anchors(gt_bboxes, num_anchors=3):
    """
    Compute anchor boxes using k-means clustering on the bounding box dimensions.
    
    Args:
        gt_bboxes (list): A list of bounding boxes in (center_z, center_y, center_x, depth, height, width) format.
        num_anchors (int): Number of anchor boxes to generate.
        
    Returns:
        np.ndarray: Anchor boxes as an array of shape (num_anchors, 3) representing (depth, height, width).
    """
    # Extract depth, height, and width of each bounding box
    dimensions = np.array([[bbox[3], bbox[4], bbox[5]] for bbox in gt_bboxes])
    
    # Run k-means clustering
    kmeans = KMeans(n_clusters=num_anchors, random_state=0, n_init=10).fit(dimensions)
    
    # Return the cluster centers as anchor boxes
    return kmeans.cluster_centers_



data_npz = 'D:\Bleeding_DATA\split_withouthead'
root_data = r'D:\Bleeding_DATA\withouthead'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dats = range(1,7)
n_ch = 3
# Initialize a list to hold all ground truth bounding boxes across the dataset
all_bounding_boxes = []

for i in dats:
    # Load the data paths
    data_npz_i = join(data_npz, 'group_' + str(i) + '.txt')
    in_path_list = []
    with open(data_npz_i, 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))
    
    for it, ids in enumerate(in_path_list):
        # it = 0; ids = in_path_list[it]
        print(f"Processing case {it + 1} in group {i}")
        # org_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
        org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
        
        # Extract bounding boxes from the ground truth label
        # gt_bboxes = extract_real_center_from_mask(org_label)
        gt_bboxes = extract_vois_from_multilabel(org_label)
        
        # Append all bounding boxes to the global list
        all_bounding_boxes.extend(gt_bboxes)

# Compute anchors using k-means clustering
num_anchors = 2 # You can change this to the desired number of anchors
anchors = compute_anchors(all_bounding_boxes, num_anchors=num_anchors)

# Print the computed anchors
print("Computed Anchors (normalized to grid size):")
for i, anchor in enumerate(anchors):
    print(f"Anchor {i + 1}: Depth = {anchor[0]:.2f}, Height = {anchor[1]:.2f}, Width = {anchor[2]:.2f}")



# Define normalization factor
normalization_factor = 8 # define by 96->> 12 

# Normalize the anchors
normalized_anchors = [
    (anchor[0] / normalization_factor, anchor[1] / normalization_factor, anchor[2] / normalization_factor)
    for anchor in [(11.94, 13.47, 13.91), (119.43, 90.14, 105.71), (41.98, 41.30, 46.43)]
]
# Rounded Anchors: [(1.5, 1.7, 1.7),(14.9, 11.3, 13.2),(5.3, 5.2, 5.8)]

# Print normalized anchors
print("Normalized Anchors:")
for i, anchor in enumerate(normalized_anchors):
    print(f"Anchor {i + 1}: Depth = {anchor[0]:.2f}, Height = {anchor[1]:.2f}, Width = {anchor[2]:.2f}")

#  Meaning of Anchor Order
# Anchors are typically matched with ground truth bounding boxes during training.
# The matching process often involves calculating the IoU (Intersection over Union) between ground truth boxes and anchors to find the best match.
# The order of anchors does not directly affect the matching itself because each anchor is compared individually to ground truth boxes.
# However:

# The model predictions will correspond to the anchor order. For example, the first set of predictions in the model output corresponds to the first anchor, the second set to the second anchor, and so on.

