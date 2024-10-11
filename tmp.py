# -*- coding: utf-8 -*-
"""
Created on Wed Sep 11 11:43:53 2024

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
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from scipy.ndimage import find_objects


def extract_single_object_bbox(mask):
    # Find indices where the object is located (non-zero elements)
    object_voxels = np.argwhere(mask)
    
    # Get the min and max coordinates along each axis (z, y, x)
    zmin, ymin, xmin = object_voxels.min(axis=0)
    zmax, ymax, xmax = object_voxels.max(axis=0)
    
    # Return the bounding box (xmin, ymin, zmin, xmax, ymax, zmax)
    return (xmin, ymin, zmin, xmax + 1, ymax + 1, zmax + 1)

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

def extract_centers_from_mask(labeled_mask):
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
    bboxes = []
    for i in x_non_zero:
        indices = np.argwhere(labeled_mask == i)

        # Get the min and max coordinates along each axis
        z_min, y_min, x_min = indices.min(axis=0)
        z_max, y_max, x_max = indices.max(axis=0)

        # Calculate the center and size of the bounding box
        x_center = (x_min + x_max) / 2.0
        y_center = (y_min + y_max) / 2.0
        z_center = (z_min + z_max) / 2.0
        
        width = x_max - x_min + 1  # Add 1 for inclusive range
        height = y_max - y_min + 1
        depth = z_max - z_min + 1

        # Append the bounding box in the required format
        bboxes.append((x_center, y_center, z_center, width, height, depth))

    return bboxes

def normalize_3d_bbox(bbox, input_shape):
    W, H, D = input_shape  # Now in the order (x, y, z)
    x_center, y_center, z_center, width, height, depth = bbox
    
    # Normalize based on width, height, and depth
    x_center /= W
    y_center /= H
    z_center /= D
    width /= W
    height /= H
    depth /= D
    
    return (x_center, y_center, z_center, width, height, depth)

def create_3d_grid_labels(true_boxes, grid_size, input_shape):
    W, H, D = input_shape  # Ensure it's (W, H, D) format
    S = grid_size
    grid_labels = np.zeros((S, S, S, 7))  # (x, y, z, w, h, d, confidence)

    for bbox in true_boxes:
        x_center, y_center, z_center, width, height, depth = normalize_3d_bbox(bbox, input_shape)

        # Map the center coordinates to grid space
        grid_x = int(x_center * S)
        grid_y = int(y_center * S)
        grid_z = int(z_center * S)

        # Assign the bounding box to the grid cell
        grid_labels[grid_x, grid_y, grid_z] = [x_center, y_center, z_center, width, height, depth, 1.0]
    
    return grid_labels



class Custom3DDatasetFromNumpy(Dataset):
    def __init__(self, data_array, mask_list, grid_size=12):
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
        data = self.data_array[idx]  # Shape: [94, 94, 94]
        
        # Load the corresponding mask
        mask = self.mask_list[idx]  # Shape: [94, 94, 94]

        # Generate position and classification ground truth from the mask
        real_bbx = extract_bounding_boxes_from_mask(mask[0]) # extract real box
        normalized_bboxes = [normalize_bounding_box(bbox, mask[0].shape) for bbox in real_bbx] # norm box
        position_gt, classification_gt = create_3d_grid_gt_separate(normalized_bboxes, grid_size=self.grid_size) # extract grid from norm box

        # Convert to torch tensors
        data_tensor = torch.tensor(data, dtype=torch.float32)  # Input data
        position_gt_tensor = torch.tensor(position_gt, dtype=torch.float32)  # Position ground truth
        classification_gt_tensor = torch.tensor(classification_gt, dtype=torch.float32)  # Classification ground truth
        
        return data_tensor, position_gt_tensor, classification_gt_tensor

import pandas as pd

def record_loss(loss_records, epoch, avg_total_loss, file_path="training_losses.xlsx"):
    # Prepare the loss data for the current epoch
    loss_data = {
        'Epoch': epoch,
        'Total Loss': avg_total_loss
    }
    
    # Append the current epoch's loss data to the records
    loss_records.append(loss_data)
    
    # Convert the list of records to a DataFrame
    df = pd.DataFrame(loss_records)
    
    # Write the DataFrame to an Excel file (overwrite the file each time)
    df.to_excel(file_path, index=False)

def grid_to_normalized_bboxes(grid_predictions, grid_size, img_size):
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
    for x in range(S):
        for y in range(S):
            for z in range(S):
                # Get the prediction for the current grid cell
                bbox_pred = grid_predictions[x, y, z]
                # Extract (x_center, y_center, z_center, width, height, depth, confidence)
                x_center, y_center, z_center, w, h, d, confidence = bbox_pred.tolist()
                
                # Convert to normalized coordinates and include confidence
                normalized_bboxes.append([
                    (x + x_center) / S,  # Normalize to [0, 1] in x-direction
                    (y + y_center) / S,  # Normalize to [0, 1] in y-direction
                    (z + z_center) / S,  # Normalize to [0, 1] in z-direction
                    w / S,  # Normalize width
                    h / S,  # Normalize height
                    d / S,  # Normalize depth
                    confidence  # Confidence score remains the same
                ])
    return np.array(normalized_bboxes)

root_npz = r'D:\tmp\lung_cad_npz_data'
root_output = r'D:\Repositories\yoloDet\nodule_remote'
data_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['data'].astype(np.float32)
data_tmp = data_tmp[:100,np.newaxis,...]
gt_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['label'].astype(np.uint8)
gt_tmp = gt_tmp[:100,np.newaxis,...]


voi_size = 96
grid_size  = 12
data_tmp, gt_tmp = data_augmentation.get_data(data_tmp,
                               gt_tmp,
                               voi_size = voi_size,
                               augmentation_num = 0,
                               shuffle=False)
data_tmp = data_tmp.astype(np.float32)
gt_tmp = gt_tmp>0.5

validation_dataset = Custom3DDatasetFromNumpy(data_tmp, gt_tmp, grid_size=grid_size)

data_tensor, position_gt_tensor, classification_gt_tensor = validation_dataset[0]

in_channel_num = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model_scratch.Model(in_channel_num).to(device)
model.load_state_dict(torch.load(join(root_output, "best_model.pth")))
model.eval()


coba = gt_tmp[0][0]  # one mask
real_bbx = extract_bounding_boxes_from_mask(coba) # extract real box
normalized_bboxes = [normalize_bounding_box(bbox,  [voi_size,voi_size,voi_size]) for bbox in real_bbx] # norm box
position_gt, classification_gt = create_3d_grid_gt_separate(normalized_bboxes, grid_size=grid_size) # extract grid from norm box

# confirm reverse flow - gird-> norm box -> real box
start_pos = [0,0,0]
normalized_bboxes2,confs = reverse_grid_to_normalized_bbox(position_gt, classification_gt, grid_size=grid_size)
real_bbx2 = reverse_normalized_bbox_to_real_bbox(normalized_bboxes2, mask_shape=(voi_size, voi_size, voi_size))
  #--->>>> reverse result is same to the original input.... >>> PROVEN << ======


coba = gt_tmp[0][0]  # one mask
real_bbx3 = extract_centers_from_mask(coba) # extract real box
normalized_bboxes3 = [normalize_3d_bbox(bbox, coba.shape ) for bbox in real_bbx3] # norm box
data_grid = create_3d_grid_labels(real_bbx3, grid_size, coba.shape )

data_norm = grid_to_normalized_bboxes(data_grid, (12,12,12), (96,96,96) )
data_norm = data_norm[data_norm[:,-1]>0.5,:]



normalized_bboxes2,confs = reverse_grid_to_normalized_bbox(np.array(position_gt_tensor), np.array(classification_gt_tensor), grid_size=grid_size)
real_bbx2 = reverse_normalized_bbox_to_real_bbox(normalized_bboxes2, mask_shape=(voi_size, voi_size, voi_size))

#===== >> now we predict  <<===========
thres = 0.95
with torch.no_grad():
    patch = torch.from_numpy(data_tmp[0])
    classification_output, position_output  = model(patch.unsqueeze(0).to(device,dtype=torch.float))
    position_output = position_output[0].cpu().numpy().squeeze()
    classification_output = classification_output[0].cpu().numpy().squeeze()
    # reverse process 
position_output = np.transpose(position_output, (1, 2, 3, 0))  # New shape: (12, 12, 12, 6)
normalized_bboxes_hasil,convs = reverse_grid_to_normalized_bbox(position_output, classification_output, grid_size=grid_size, thres = thres)
real_bbx_hasil = reverse_normalized_bbox_to_real_bbox(normalized_bboxes_hasil, mask_shape=(voi_size, voi_size, voi_size))


