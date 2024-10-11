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
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from tqdm.auto import tqdm
def extract_single_object_bbox(mask):
    # Find indices where the object is located (non-zero elements)
    object_voxels = np.argwhere(mask)
    
    # Get the min and max coordinates along each axis (z, y, x)
    zmin, ymin, xmin = object_voxels.min(axis=0)
    zmax, ymax, xmax = object_voxels.max(axis=0)
    
    # Return the bounding box (xmin, ymin, zmin, xmax, ymax, zmax)
    return (xmin, ymin, zmin, xmax + 1, ymax + 1, zmax + 1)


def extract_normalized_bbox(mask):
    # Get the indices where the object exists in the 3D mask
    object_voxels = np.argwhere(mask)
    
    # Find the min and max coordinates along each axis (z, y, x)
    zmin, ymin, xmin = object_voxels.min(axis=0)
    zmax, ymax, xmax = object_voxels.max(axis=0)
    
    # Calculate the bounding box dimensions (depth, height, width)
    depth = zmax - zmin + 1
    height = ymax - ymin + 1
    width = xmax - xmin + 1
    
    # Calculate the center of the bounding box
    center_z = (zmin + zmax) / 2
    center_y = (ymin + ymax) / 2
    center_x = (xmin + xmax) / 2
    
    # Normalize the center coordinates and dimensions (w, h, d) with respect to the mask shape
    mask_depth, mask_height, mask_width = mask.shape
    normalized_center_z = center_z / mask_depth
    normalized_center_y = center_y / mask_height
    normalized_center_x = center_x / mask_width
    normalized_depth = depth / mask_depth
    normalized_height = height / mask_height
    normalized_width = width / mask_width
    
    return (normalized_center_x, normalized_center_y, normalized_center_z, 
            normalized_width, normalized_height, normalized_depth)


def create_3d_grid_gt_separate(mask, grid_size=12):
    """
    Create ground truth tensors for position (regression) and object existence (classification).
    
    Args:
        mask: 3D binary mask.
        grid_size: Number of cells in each dimension (e.g., 12 for a 12x12x12 grid).
        
    Returns:
        Two ground truth tensors:
        - position_gt: Tensor of size (grid_size, grid_size, grid_size, 6) for position regression (center_x, center_y, center_z, width, height, depth).
        - classification_gt: Tensor of size (grid_size, grid_size, grid_size, 1) for classification (object existence: 1 or 0).
    """
    # Initialize ground truth tensors
    position_gt = np.zeros((grid_size, grid_size, grid_size, 6))  # For center and size (x, y, z, w, h, d)
    classification_gt = np.zeros((grid_size, grid_size, grid_size, 1))  # For object existence (1 or 0)
    
    # Extract bounding box details from the mask (assuming one object)
    center_x, center_y, center_z, width, height, depth = extract_normalized_bbox(mask)

    # Determine which grid cell the object belongs to
    grid_cell_x = int(center_x * grid_size)
    grid_cell_y = int(center_y * grid_size)
    grid_cell_z = int(center_z * grid_size)

    # Ensure grid indices are within bounds
    grid_cell_x = min(grid_cell_x, grid_size - 1)
    grid_cell_y = min(grid_cell_y, grid_size - 1)
    grid_cell_z = min(grid_cell_z, grid_size - 1)

    # Fill the position ground truth with normalized center and dimensions
    position_gt[grid_cell_z, grid_cell_y, grid_cell_x] = [
        center_x, center_y, center_z,  # Normalized center of the object
        width, height, depth           # Normalized width, height, depth
    ]

    # Fill the classification ground truth with the object existence flag
    classification_gt[grid_cell_z, grid_cell_y, grid_cell_x] = [1]  # Object exists
    
    return position_gt, classification_gt


# class Custom3DDatasetFromNumpy(Dataset):
#     def __init__(self, data_array, mask_list, grid_size=12):
#         """
#         Custom dataset to handle 3D inputs from a NumPy array and their corresponding masks.
        
#         Args:
#             data_array: NumPy array of 3D input data (e.g., shape [100, 94, 94, 94]).
#             mask_list: List of corresponding 3D binary masks (one mask per input).
#             grid_size: Size of the grid for generating ground truth labels (e.g., 12 for 12x12x12).
#         """
#         self.data_array = data_array  # Numpy array [100, 94, 94, 94]
#         self.mask_list = mask_list    # List of binary masks
#         self.grid_size = grid_size

#     def __len__(self):
#         return self.data_array.shape[0]  # Return the number of samples (100 in this case)

#     def __getitem__(self, idx):
#         # Load input data from the numpy array
#         data = self.data_array[idx]  # Shape: [94, 94, 94]
        
#         # Load the corresponding mask
#         mask = self.mask_list[idx]  # Shape: [94, 94, 94]

#         # Generate position and classification ground truth from the mask
#         position_gt, classification_gt = create_3d_grid_gt_separate(mask[0], grid_size=self.grid_size)  #mask[0]--> eliminate channel

#         # Convert to torch tensors
#         data_tensor = torch.tensor(data, dtype=torch.float32)  # Input data
#         position_gt_tensor = torch.tensor(position_gt, dtype=torch.float32)  # Position ground truth
#         classification_gt_tensor = torch.tensor(classification_gt, dtype=torch.float32)  # Classification ground truth
        
#         return data_tensor, position_gt_tensor, classification_gt_tensor
    
class Custom3DDatasetFromNumpy(Dataset):
    def __init__(self, data_array, mask_list, voi_size=96, grid_size=12, 
                 augmentation_num = 0, augment_fn=None):
        """
        Custom dataset to handle 3D inputs from a NumPy array with on-the-fly augmentation.

        Args:
            data_array: NumPy array of 3D input data (e.g., shape [100, 94, 94, 94]).
            mask_list: List of corresponding 3D binary masks (one mask per input).
            grid_size: Size of the grid for generating ground truth labels (e.g., 12 for 12x12x12).
            augment_fn: Augmentation function to apply on-the-fly.
        """
        self.data_array = data_array  # Numpy array [100, 94, 94, 94]
        self.mask_list = mask_list    # List of binary masks
        self.voi_size = voi_size
        self.grid_size = grid_size
        self.augmentation_num = augmentation_num
        self.augment_fn = augment_fn  # Augmentation function to apply, if any

    def __len__(self):
        return self.data_array.shape[0]  # Return the number of samples (100 in this case)

    def __getitem__(self, idx):
        # Load input data from the numpy array
        data = self.data_array[idx]  # Shape: [94, 94, 94]
        data = data[np.newaxis,...]
        # Load the corresponding mask
        mask = self.mask_list[idx]  # Shape: [94, 94, 94]
        mask = mask[np.newaxis,...]
        # Apply augmentation if the function is provided
        if self.augment_fn == None:
            data, mask = self.augment_fn(data,
                                           mask,
                                           voi_size = self.voi_size,
                                           augmentation_num = 0,
                                           shuffle=False)
        else :
            data, mask = self.augment_fn(data,
                                           mask,
                                           voi_size = voi_size,
                                           augmentation_num = self.augmentation_num,
                                           shift_max = 32,
                                           do_zoom=False,
                                           do_rotation90=True,
                                           shuffle=True)
        # print(mask.shape)
        # Initialize lists to hold ground truth for each augmentation
        position_gt_list = []
        classification_gt_list = []

        # Loop through each augmented sample
        for aug_idx in range(self.augmentation_num+1):  # +1 to include original sample
            current_mask = mask[aug_idx,0,...]  # Extract current augmented mask

            # Generate position and classification ground truth from the mask
            position_gt, classification_gt = create_3d_grid_gt_separate(
                current_mask, grid_size=self.grid_size)  # Remove channel

            # Append to lists
            position_gt_list.append(position_gt)
            classification_gt_list.append(classification_gt)

        # Stack the ground truth tensors along a new dimension (batch)
        position_gt_tensor = torch.tensor(np.stack(position_gt_list), dtype=torch.float32)  # [N, 12, 12, 12, 6]
        classification_gt_tensor = torch.tensor(np.stack(classification_gt_list), dtype=torch.float32)  # [N, 12, 12, 12, 1]

        # Convert data to tensor
        data_tensor = torch.tensor(data, dtype=torch.float32)  # [N, ch, 96, 96, 96]

        return data_tensor, position_gt_tensor, classification_gt_tensor

import pandas as pd

def record_loss(loss_records, epoch, avg_position_loss, avg_classification_loss, avg_total_loss, file_path="training_losses.xlsx"):
    # Prepare the loss data for the current epoch
    loss_data = {
        'Epoch': epoch,
        'Position Loss': avg_position_loss,
        'Classification Loss': avg_classification_loss,
        'Total Loss': avg_total_loss
    }
    
    # Append the current epoch's loss data to the records
    loss_records.append(loss_data)
    
    # Convert the list of records to a DataFrame
    df = pd.DataFrame(loss_records)
    
    # Write the DataFrame to an Excel file (overwrite the file each time)
    df.to_excel(file_path, index=False)


# precision, recall, f1_score = compute_metrics(pred_boxes, true_boxes)
# print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1_score:.4f}")

# os.chdir(r'D:\Bleeding_Codes\bleeding_detection\utils')
os.chdir(r'D:\Repositories\yoloDet')
import data_augmentation
# os.chdir('/mnt/d/Repositories/yoloDet')
import model_scratch


root_npz = r'D:\tmp\lung_cad_npz_data'
root_output = r'D:\Repositories\yoloDet\nodule'

# root_npz = '/mnt/d/tmp/lung_cad_npz_data'
# root_output = '/mnt/d/Repositories/yoloDet/nodule'

# training_data_for_3d_unet_483_w128_aug0
data_train = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
data_train = data_train[:,np.newaxis,...]
gt_train = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
gt_train = gt_train[:,np.newaxis,...]

data_val = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
data_val = data_val[:,np.newaxis,...]
gt_val = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
gt_val = gt_val[:,np.newaxis,...]

num_epochs = 40
augmentation_num = 3
voi_size = 96
grid_size=12
batch_size = 2



# Weight for position and classification loss
lambda_pos = 1.0
lambda_cls = 1.0
# Define the position loss (regression loss) - Smooth L1 Loss or MSE Loss
position_loss_fn = nn.MSELoss()  # You can also use nn.MSELoss()
# Define the classification loss (binary cross-entropy)
classification_loss_fn = nn.BCELoss()  # nn.CrossEntropyLoss() ->For multi classification


in_channel_num = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model_scratch.Model(in_channel_num).to(device)

# Define optimizer: Adam is a popular choice for deep learning tasks
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# Scheduler to decrease learning rate every 10 epochs by a factor of 0.1
# scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

train_loss_records=[]
val_loss_records=[]
best_val_loss = 1000
for epoch in range(num_epochs):
    # epoch=0
    # Set training dataset
    # data_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['data'].astype(np.float32)
    # data_tmp = data_tmp[:,np.newaxis,...]
    # gt_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['label'].astype(np.uint8)
    # gt_tmp = gt_tmp[:,np.newaxis,...]
    
    # augmented_data, augmented_label = data_augmentation.get_data(data_train,
    #                                gt_train,
    #                                voi_size = voi_size,
    #                                augmentation_num = augmentation_num,
    #                                shift_max = 32,
    #                                do_zoom=False,
    #                                do_rotation90=True,
    #                                shuffle=True)
    # augmented_data = augmented_data.astype(np.float32)
    # augmented_label = augmented_label>0.5
    
    training_dataset = Custom3DDatasetFromNumpy(
                                data_train, gt_train, voi_size=voi_size, grid_size=grid_size, 
                                augmentation_num = augmentation_num, augment_fn=data_augmentation.get_data)
    
    # training_dataset = Custom3DDatasetFromNumpy(augmented_data, augmented_label, grid_size=12)
    training_loader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)
    
    
    # training
    
    # Initialize accumulators
    total_loss_epoch = 0.0
    position_loss_epoch = 0.0
    classification_loss_epoch = 0.0
    dataaug = augmentation_num+1
    num_batches = len(training_loader)
    
    model.train()
    # for batch_idx, (data, label_position, label_classification) in enumerate(training_loader):
    for batch_idx, (data, label_position, label_classification) in tqdm(enumerate(training_loader), 
                                                                    total=len(training_loader), 
                                                                    desc="Training", 
                                                                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt}"):
        data = data.reshape(-1, in_channel_num, voi_size, voi_size, voi_size)
        label_position = label_position.reshape(-1, grid_size, grid_size, grid_size, 6)
        label_classification = label_classification.reshape(-1, grid_size, grid_size, grid_size, 1)
        n = data.shape[0]
        
        data = data.to(device)  # Send input data to device
        label_position = label_position.to(device)  # Send position labels to device [batch, 12, 12, 12, poss]
        label_position = label_position.permute(0, 4, 1, 2, 3) # [batch, poss, 12, 12, 12]
        label_classification = label_classification.to(device)  # Send classification labels to device
        label_classification = label_classification.permute(0, 4, 1, 2, 3)
        
        optimizer.zero_grad()  # Clear previous gradients
        # Now you can pass data and labels into your model
        output_classification, output_position = model(data)
        
        
        # Compute position loss (regression loss)
        position_loss = position_loss_fn(output_position[0], label_position)
        # Compute classification loss (BCE for existence of object)
        classification_loss = classification_loss_fn(output_classification[0], label_classification)
        # Combine the losses
        total_loss = lambda_pos * position_loss + lambda_cls * classification_loss
        
        total_loss.backward() # Backpropagation
        optimizer.step()  # Update model parameters
    
        # Accumulate losses for the epoch
        total_loss_epoch += total_loss.item()/n  # Convert to scalar and accumulate
        position_loss_epoch += position_loss.item()/n
        classification_loss_epoch += classification_loss.item()/n
    
    
    # Compute average losses for the epoch
    avg_total_loss = total_loss_epoch / num_batches
    avg_position_loss = position_loss_epoch / num_batches
    avg_classification_loss = classification_loss_epoch / num_batches
    
    # Optionally, print or save the losses
    print(f"Epoch [{epoch}/{num_epochs}] - Avg Total Loss: {avg_total_loss:.4f}, "
          f"Avg Position Loss: {avg_position_loss:.4f}, Avg Classification Loss: {avg_classification_loss:.4f}")
    
    # Optionally, record to a file
    record_loss(train_loss_records, epoch, avg_position_loss, 
                avg_classification_loss, avg_total_loss, file_path=join(root_output, "training_losses.xlsx"))
    
    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # del augmented_data, augmented_label
    # ============================================
    #=============   VALIDATING   =================
    # data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
    # data_tmp = data_tmp[:,np.newaxis,...]
    # gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
    # gt_tmp = gt_tmp[:,np.newaxis,...]
    
    # augmented_data, augmented_label = data_augmentation.get_data(data_val,
    #                                gt_val,
    #                                voi_size = voi_size,
    #                                augmentation_num = 0,
    #                                shuffle=False)
    # augmented_data = augmented_data.astype(np.float32)
    # augmented_label = augmented_label>0.5
    
    validation_dataset = Custom3DDatasetFromNumpy(
                                data_val, gt_val, voi_size=voi_size, grid_size=grid_size)
    
    # validation_dataset = Custom3DDatasetFromNumpy(augmented_data, augmented_label, grid_size=12)
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False)
    
    
    # Initialize accumulators
    total_val_loss = 0.0
    position_val_loss = 0.0
    classification_val_loss = 0.0
    dataaug = 1
    num_batches_val = len(validation_dataset)
    model.eval()
    with torch.no_grad():  # Disable gradient calculation for validation
        for batch_idx, (data, label_position, label_classification) in enumerate(validation_loader):
            data = data.reshape(-1, in_channel_num, voi_size, voi_size, voi_size)
            label_position = label_position.reshape(-1, grid_size, grid_size, grid_size, 6)
            label_classification = label_classification.reshape(-1, grid_size, grid_size, grid_size, 1)
            n = data.shape[0]
            
            data = data.to(device)
            label_position = label_position.to(device)  # Send position labels to device [batch, 12, 12, 12, poss]
            label_position = label_position.permute(0, 4, 1, 2, 3) # [batch, poss, 12, 12, 12]
            label_classification = label_classification.to(device)  # Send classification labels to device
            label_classification = label_classification.permute(0, 4, 1, 2, 3)
    
            output_classification, output_position = model(data)
            # Compute validation losses
            # Compute position loss (regression loss)
            position_loss = position_loss_fn(output_position[0], label_position)
            # Compute classification loss (BCE for existence of object)
            classification_loss = classification_loss_fn(output_classification[0], label_classification)
            # Combine the losses
            total_loss = lambda_pos * position_loss + lambda_cls * classification_loss
    
            # Accumulate losses for the epoch
            total_val_loss += total_loss.item()/n
            position_val_loss += position_loss.item()/n
            classification_val_loss += classification_loss.item()/n
    
    # Compute average validation losses
    avg_val_total_loss = total_val_loss / num_batches_val
    avg_val_position_loss = position_val_loss / num_batches_val
    avg_val_classification_loss = classification_val_loss / num_batches_val
    
    # Optionally, print or save the losses
    print(f" Validation => - Avg Total Loss: {avg_val_total_loss:.4f}, "
          f"Avg Position Loss: {avg_val_position_loss:.4f}, Avg Classification Loss: {avg_val_classification_loss:.4f}")
    
    # Optionally, record to a file
    record_loss(val_loss_records, epoch, avg_val_position_loss, 
                avg_val_classification_loss, avg_val_total_loss, file_path=join(root_output, "val_losses.xlsx"))
    
    
    if avg_val_total_loss < best_val_loss:
        best_val_loss = avg_val_total_loss
        torch.save(model.state_dict(), join(root_output, "best_model.pth"))
    
    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # del augmented_data, augmented_label




# data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
# data_tmp = data_tmp[:,np.newaxis,...]
# gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
# gt_tmp = gt_tmp[:,np.newaxis,...]


# data_tmp, gt_tmp = data_augmentation.get_data(data_tmp,
#                                gt_tmp,
#                                voi_size = voi_size,
#                                augmentation_num = 0,
#                                shuffle=False)

# position_gt, classification_gt = create_3d_grid_gt_separate(gt_tmp[0,0,...], 12)  #mask[0]--> eliminate channel

# model.eval()
# with torch.no_grad():
#     label_position = torch.from_numpy(position_gt[np.newaxis]).to(device)  # Send position labels to device [batch, 12, 12, 12, poss]
#     label_position = label_position.permute(0, 4, 1, 2, 3) # [batch, poss, 12, 12, 12]
#     label_classification = torch.from_numpy(classification_gt[np.newaxis]).to(device)  # Send classification labels to device
#     label_classification = label_classification.permute(0, 4, 1, 2, 3)
    
#     data = torch.tensor(data_tmp[0:1,...], dtype=torch.float32).to(device) 
#     output_classification, output_position = model(data)
    
#     output_position = np.array(output_position[0].cpu())[0]
    
    
    
#     # Compute validation losses
#     # Compute position loss (regression loss)
#     position_loss = position_loss_fn(output_position[0], label_position)
#     # Compute classification loss (BCE for existence of object)
#     classification_loss = classification_loss_fn(output_classification[0], label_classification)









