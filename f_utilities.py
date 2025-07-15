# -*- coding: utf-8 -*-
"""
Created on Tue Jan 14 10:12:26 2025

@author: rizki
"""


import numpy as np
import os
from os.path import join
from skimage import io
import SimpleITK as sitk
import torch
from scipy.ndimage import find_objects
from scipy.ndimage import binary_dilation, binary_fill_holes
from skimage.morphology import ball
from torch.utils.data import Dataset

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


class Custom3DDatasetFromNumpy_multiscale(Dataset):
    def __init__(self, data_array, mask_list, grid_size=[6, 12, 24]):
        """
        Custom dataset to handle 3D inputs from a NumPy array and their corresponding masks.
        
        Args:
            data_array: NumPy array of 3D input data (e.g., shape [100, 94, 94, 94]).
            mask_list: List of corresponding 3D binary masks (one mask per input).
            grid_size: Size of the grid for generating ground truth labels (e.g., 12 for 12x12x12).
        """
        self.data_array = data_array  # Numpy array [100, 94, 94, 94]
        self.mask_list = mask_list    # List of binary masks
        self.grid_size = grid_size

    def __len__(self):
        return self.data_array.shape[0]  # Return the number of samples (100 in this case)

    def __getitem__(self, idx):
        # Load input data from the numpy array
        data = self.data_array[idx]  # Shape: [ch, 94, 94, 94]
        
        # Load the corresponding mask
        mask = self.mask_list[idx][0]  # Shape: [94, 94, 94], 0-> chennel
        # --->>>>   re-labelling    <<<<-------
        # structure = np.ones((3, 3, 3), dtype=int)
        # mask, num_label = label(mask.astype(np.uint8), structure)
        mask2=np.zeros(mask.shape).astype(np.uint8)
        d = np.unique(mask)
        d = d[d != 0]
        for ci, cc in enumerate(d):
            mask2[mask==cc] = ci+1
        mask = mask2.copy()
        # Generate position and classification ground truth from the mask
        if np.sum(mask) != 0:
            real_bbx = extract_real_center_from_mask(mask)  # Extract bounding boxes
            normalized_bboxes = [normalize_bounding_box_center(bbox, mask.shape) for bbox in real_bbx]  # Normalize bboxes
        
        position_gt_tensors = []; classification_gt_tensors = []
        for i_sc in range(len(self.grid_size)):
            if np.sum(mask) == 0:  # Check if this is a negative sample (no object in the mask)
                # For negative samples, we set the ground truth tensors accordingly:
                position_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 6))  # All zeros for position
                classification_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 1))  # All zeros for classification
            else:
                # For positive samples (with objects):
                position_gt, classification_gt = center_create_3d_grid_gt_separate(normalized_bboxes, grid_size=self.grid_size[i_sc])  # Create ground truth
            # Convert to torch tensors
            data_tensor = torch.tensor(data, dtype=torch.float32)  # Input data
            position_gt_tensors.append(torch.tensor(position_gt, dtype=torch.float32))  # Position ground truth
            classification_gt_tensors.append(torch.tensor(classification_gt, dtype=torch.float32))  # Classification ground truth
        
        return data_tensor, position_gt_tensors, classification_gt_tensors
    
    
############====================   ANCHOR BASED  ============================
#============================================================================

def compute_iou_3d_n(anchor_bbox, bbox):
    # Compute IoU for 3D boxes (same as before)
    x_min_a, y_min_a, z_min_a, x_max_a, y_max_a, z_max_a = anchor_bbox
    x_min_b, y_min_b, z_min_b, x_max_b, y_max_b, z_max_b = bbox

    x_min_inter = np.maximum(x_min_a, x_min_b)
    y_min_inter = np.maximum(y_min_a, y_min_b)
    z_min_inter = np.maximum(z_min_a, z_min_b)

    x_max_inter = np.minimum(x_max_a, x_max_b)
    y_max_inter = np.minimum(y_max_a, y_max_b)
    z_max_inter = np.minimum(z_max_a, z_max_b)

    inter_volume = np.maximum(x_max_inter - x_min_inter, 0) * \
                   np.maximum(y_max_inter - y_min_inter, 0) * \
                   np.maximum(z_max_inter - z_min_inter, 0)

    volume_a = (x_max_a - x_min_a) * (y_max_a - y_min_a) * (z_max_a - z_min_a)
    volume_b = (x_max_b - x_min_b) * (y_max_b - y_min_b) * (z_max_b - z_min_b)

    union_volume = volume_a + volume_b - inter_volume

    return inter_volume / union_volume if union_volume > 0 else 0

def compute_iou_matrix_n(center_z, center_y, center_x, depth, height, width, anchors):
    """
    Compute the IoU between the ground truth bounding box and the anchors.

    Args:
        center_z, center_y, center_x: The center coordinates of the ground truth bounding box.
        depth, height, width: The depth, height, and width of the ground truth bounding box.
        anchors: List of anchor boxes, each with (center_z, center_y, center_x, depth, height, width).
    
    Returns:
        iou_matrix: A 1D array where each element is the IoU between the ground truth and each anchor.
    """
    iou_matrix = []
    
    for anchor in anchors:
        anchor_center_z, anchor_center_y, anchor_center_x, anchor_depth, anchor_height, anchor_width = anchor
        
        # Calculate the intersection volume
        inter_z_min = max(center_z - depth / 2, anchor_center_z - anchor_depth / 2)
        inter_z_max = min(center_z + depth / 2, anchor_center_z + anchor_depth / 2)
        inter_y_min = max(center_y - height / 2, anchor_center_y - anchor_height / 2)
        inter_y_max = min(center_y + height / 2, anchor_center_y + anchor_height / 2)
        inter_x_min = max(center_x - width / 2, anchor_center_x - anchor_width / 2)
        inter_x_max = min(center_x + width / 2, anchor_center_x + anchor_width / 2)

        # Check if there is an intersection
        inter_depth = max(0, inter_z_max - inter_z_min)
        inter_height = max(0, inter_y_max - inter_y_min)
        inter_width = max(0, inter_x_max - inter_x_min)

        intersection_volume = inter_depth * inter_height * inter_width
        
        # If there's no intersection, IoU is 0
        if intersection_volume == 0:
            iou_matrix.append(0)
            continue
        
        # Calculate the union volume
        ground_truth_volume = depth * height * width
        anchor_volume = anchor_depth * anchor_height * anchor_width
        union_volume = ground_truth_volume + anchor_volume - intersection_volume
        
        # Calculate IoU
        iou = intersection_volume / union_volume
        iou_matrix.append(iou)
    
    return np.array(iou_matrix)


def anchor_based_gt(norm_bboxes, anchors, grid_size=12):
    """
    Create anchor-based ground truth.
    
    Args:
        norm_bboxes: Normalized bounding boxes [(center_z, center_y, center_x, depth, height, width)].
        anchors: List of anchors of shape (num_anchors, 6), where each anchor has (depth, height, width).
        grid_size: Size of the grid (e.g., 12x12x12).
        
    Returns:
        Two tensors: position_gt (for regression) and classification_gt (for classification).
    """
    position_gt = np.zeros((grid_size, grid_size, grid_size, 6))  # For center and size (z, y, x, d, h, w)
    classification_gt = np.zeros((grid_size, grid_size, grid_size, 1))  # For object existence (1 or 0)
    
    for bbox in norm_bboxes:
        center_z, center_y, center_x, depth, height, width = bbox

        # Find the best matching anchor using IoU
        iou_matrix = compute_iou_matrix_n(center_z, center_y, center_x, depth, height, width, anchors)
        best_anchor = np.argmax(iou_matrix, axis=-1)

        # Determine the grid cell corresponding to the object
        grid_cell_z = int(center_z * grid_size)
        grid_cell_y = int(center_y * grid_size)
        grid_cell_x = int(center_x * grid_size)
        
        # Ensure indices are within bounds
        grid_cell_z = min(grid_cell_z, grid_size - 1)
        grid_cell_y = min(grid_cell_y, grid_size - 1)
        grid_cell_x = min(grid_cell_x, grid_size - 1)

        # If a valid anchor was found, assign the regression and classification targets
        if best_anchor != -1:
            # Compute the offset between the bounding box and the best anchor
            anchor = anchors[best_anchor]
            position_gt[grid_cell_z, grid_cell_y, grid_cell_x] = [
                (center_z - anchor[0]) / anchor[0],  # Normalized position offset (z)
                (center_y - anchor[1]) / anchor[1],  # Normalized position offset (y)
                (center_x - anchor[2]) / anchor[2],  # Normalized position offset (x)
                np.log(depth / anchor[3]),  # Log scale offset (d)
                np.log(height / anchor[4]),  # Log scale offset (h)
                np.log(width / anchor[5])    # Log scale offset (w)
            ]
            classification_gt[grid_cell_z, grid_cell_y, grid_cell_x] = 1  # Indicate that there is an object
    
    return position_gt, classification_gt

class Custom3DDatasetFromNumpy_multiscale_anchor(Dataset):
    def __init__(self, data_array, mask_list, grid_size=[6, 12, 24], anchor_bboxes=None):
        """
        Custom dataset to handle 3D inputs from a NumPy array and their corresponding masks, with anchor support.
        
        Args:
            data_array: NumPy array of 3D input data (e.g., shape [100, 94, 94, 94]).
            mask_list: List of corresponding 3D binary masks (one mask per input).
            grid_size: Size of the grid for generating ground truth labels (e.g., 12 for 12x12x12).
            anchor_bboxes: List of predefined anchor boxes for the model.
        """
        self.data_array = data_array
        self.mask_list = mask_list
        self.grid_size = grid_size
        self.anchor_bboxes = anchor_bboxes  # List of anchor bounding boxes

    def __len__(self):
        return self.data_array.shape[0]

    def __getitem__(self, idx):
        data = self.data_array[idx]
        mask = self.mask_list[idx][0]

        mask2 = np.zeros(mask.shape).astype(np.uint8)
        d = np.unique(mask)
        d = d[d != 0]
        for ci, cc in enumerate(d):
            mask2[mask==cc] = ci+1
        mask = mask2.copy()

        if np.sum(mask) != 0:
            real_bbx = extract_real_center_from_mask(mask)
            normalized_bboxes = [normalize_bounding_box_center(bbox, mask.shape) for bbox in real_bbx]
        
        position_gt_tensors = []
        classification_gt_tensors = []
        for grid_size in self.grid_size:
            if np.sum(mask) == 0:
                position_gt = np.zeros((grid_size, grid_size, grid_size, 6))
                classification_gt = np.zeros((grid_size, grid_size, grid_size, 1))
            else:
                position_gt, classification_gt = anchor_based_gt( normalized_bboxes, self.anchor_bboxes, grid_size)
            
            data_tensor = torch.tensor(data, dtype=torch.float32)
            position_gt_tensors.append(torch.tensor(position_gt, dtype=torch.float32))
            classification_gt_tensors.append(torch.tensor(classification_gt, dtype=torch.float32))
        
        return data_tensor, position_gt_tensors, classification_gt_tensors

