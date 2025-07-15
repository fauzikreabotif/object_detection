# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 15:58:57 2024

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
from torch.optim.lr_scheduler import LambdaLR
import gc
from scipy.ndimage import label

def extract_single_object_bbox(mask):
    # Find indices where the object is located (non-zero elements)
    object_voxels = np.argwhere(mask)
    
    # Get the min and max coordinates along each axis (z, y, x)
    zmin, ymin, xmin = object_voxels.min(axis=0)
    zmax, ymax, xmax = object_voxels.max(axis=0)
    
    # Return the bounding box (xmin, ymin, zmin, xmax, ymax, zmax)
    return (xmin, ymin, zmin, xmax + 1, ymax + 1, zmax + 1)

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

class Custom3DDatasetFromNumpy_multiscale(Dataset):
    def __init__(self, data_array, mask_list, grid_size=[12, 24, 48]):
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
        structure = np.ones((3, 3, 3), dtype=int)
        mask, num_label = label(mask.astype(np.uint8), structure)
        # Generate position and classification ground truth from the mask
        position_gt_tensors = []; classification_gt_tensors = []
        for i_sc in range(len(self.grid_size)):
            if np.sum(mask) == 0:  # Check if this is a negative sample (no object in the mask)
                # For negative samples, we set the ground truth tensors accordingly:
                position_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 6))  # All zeros for position
                classification_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 1))  # All zeros for classification
            else:
                # For positive samples (with objects):
                real_bbx = extract_real_center_from_mask(mask)  # Extract bounding boxes
                
                normalized_bboxes = [normalize_bounding_box_center(bbox, mask.shape) for bbox in real_bbx]  # Normalize bboxes
                position_gt, classification_gt = center_create_3d_grid_gt_separate(normalized_bboxes, grid_size=self.grid_size[i_sc])  # Create ground truth
                    
            # Convert to torch tensors
            data_tensor = torch.tensor(data, dtype=torch.float32)  # Input data
            position_gt_tensors.append(torch.tensor(position_gt, dtype=torch.float32))  # Position ground truth
            classification_gt_tensors.append(torch.tensor(classification_gt, dtype=torch.float32))  # Classification ground truth
        
        return data_tensor, position_gt_tensors, classification_gt_tensors

import pandas as pd

def record_loss(loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, file_path="training_losses.xlsx"):
    # Prepare the loss data for the current epoch
    loss_data = {
        'Epoch': epoch,
        'Total Loss': avg_total_loss,
        'Confidence Loss': avg_conf_loss,
        'Coord Loss': avg_loss_coord,
        'Dims Loss': avg_loss_dims
    }
    
    # Append the current epoch's loss data to the records
    loss_records.append(loss_data)
    
    # Convert the list of records to a DataFrame
    df = pd.DataFrame(loss_records)
    
    # Write the DataFrame to an Excel file (overwrite the file each time)
    df.to_excel(file_path, index=False)


def compute_loss_yolo_multiscale(predictions, targets, scales, balance = False):
    # Initialize the loss functions
    bce_loss = nn.BCELoss()  # Binary cross-entropy for confidence
    mse_loss = nn.MSELoss()  # Mean squared error for regression

    # Define lambda values as per YOLO design
    lambda_coord = 5   # Weight for bounding box coordinate loss = 5
    lambda_noobj = 0.5  # Weight for no-object confidence loss = 0.5
    
    total_loss, total_conf_loss, total_coord_loss, total_dims_loss = 0, 0, 0, 0
    
    # Loop through each scale
    for scale_idx in range(scales):
        # Extract predictions and targets for the current scale
        conf_preds = predictions['conf_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        assert torch.all((conf_preds >= 0) & (conf_preds <= 1)), "Invalid confidence predictions!"
        conf_targets = targets['conf_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        
        bbox_preds = predictions['bbox_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)
        bbox_targets = targets['bbox_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)
        
        # Masks for positive and negative examples
        pos_mask = conf_targets > 0  # Mask for positive examples (cells containing objects)
        neg_mask = conf_targets == 0  # Mask for negative examples (cells without objects)
        num_positive_examples = pos_mask.sum().float()
        
        
        # 1. Confidence Loss
        if num_positive_examples > 0:
            conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask])
        else:
            conf_loss_pos = torch.tensor(0.0, device=conf_preds.device)

        conf_loss_neg = lambda_noobj * bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])
        conf_loss = conf_loss_pos + conf_loss_neg
        
        # 2. Bounding Box Loss (for cells with objects only)
        if num_positive_examples > 0:
            bbox_preds_flat = bbox_preds.reshape(-1, bbox_preds.size(-1))  # Flatten for indexing
            bbox_targets_flat = bbox_targets.reshape(-1, bbox_targets.size(-1))  # Flatten for indexing
            pos_mask_flat = pos_mask.reshape(-1)  # Flatten mask
            
            pred_centers = bbox_preds_flat[pos_mask_flat, :3]  # Predicted center coordinates
            target_centers = bbox_targets_flat[pos_mask_flat, :3]  # Ground truth centers
            
            pred_dims = bbox_preds_flat[pos_mask_flat, 3:]  # Predicted dimensions
            target_dims = bbox_targets_flat[pos_mask_flat, 3:]  # Ground truth dimensions
            
            # Coordinate loss
            loss_coord = lambda_coord * mse_loss(pred_centers, target_centers)
            
            # Dimension loss (square root to avoid over-penalizing large dimensions)
            loss_dims = lambda_coord * mse_loss(torch.sqrt(pred_dims), torch.sqrt(target_dims))
            
            # Total regression loss
            reg_loss = loss_coord + loss_dims
        else:
            reg_loss = torch.tensor(0.0, device=conf_loss.device)
            loss_coord = torch.tensor(0.0, device=conf_loss.device)
            loss_dims = torch.tensor(0.0, device=conf_loss.device)

        # 3. Accumulate total losses across all scales
        if balance:
            scale_weights = [1.0, 0.5, 0.25]  # Adjust based on your grid sizes or empirically
            scale_loss = scale_weights[scale_idx] * (conf_loss + reg_loss)

            # 4. Accumulate total losses across all scales
            total_loss += scale_loss
            total_conf_loss += scale_weights[scale_idx] * conf_loss
            total_coord_loss += scale_weights[scale_idx] * loss_coord
            total_dims_loss += scale_weights[scale_idx] * loss_dims
        else:
            total_loss += conf_loss + reg_loss
            total_conf_loss += conf_loss
            total_coord_loss += loss_coord
            total_dims_loss += loss_dims

    # Normalize the total loss by the number of positive examples
    if num_positive_examples > 0:
        total_loss = total_loss / num_positive_examples
        total_conf_loss = total_conf_loss / num_positive_examples
        total_coord_loss = total_coord_loss / num_positive_examples
        total_dims_loss = total_dims_loss / num_positive_examples
    
    return total_loss, total_conf_loss, total_coord_loss, total_dims_loss
# precision, recall, f1_score = compute_metrics(pred_boxes, true_boxes)
# print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1_score:.4f}")

# os.chdir(r'D:\Bleeding_Codes\bleeding_detection\utils')
# os.chdir(r'D:\Repositories\yoloDet')
import data_augmentation
import model_multiscales # grid_size  = [12, 24, 48]
import retinanet_resnet50fpn # grid_size  = [24, 12, 6]




root_npz = r'D:\tmp\lung_cad_npz_data'
root_output = r'D:\Repositories\yoloDet\output_trial'

# root_npz = '/mnt/d/tmp/lung_cad_npz_data'
# root_output = '/mnt/d/Repositories/yoloDet/data'

# training_data_for_3d_unet_483_w128_aug0
#training_mix_positive_negative
# data_train = np.load(join(root_npz, 'training_mix_positive_negative.npz'))['data'].astype(np.float32)
# # data_train = data_train[:,np.newaxis,...]
# gt_train = np.load(join(root_npz, 'training_mix_positive_negative.npz'))['label'].astype(np.uint8)
# # gt_train = gt_train[:,np.newaxis,...]

# data_val = np.load(join(root_npz, 'validation_mix_positive_negative.npz'))['data'].astype(np.float32)
# # data_val = data_val[:,np.newaxis,...]
# gt_val = np.load(join(root_npz, 'validation_mix_positive_negative.npz'))['label'].astype(np.uint8)
# gt_val = gt_val[:,np.newaxis,...]

num_epochs = 100 
augmentation_num = 2
voi_size = 96
grid_size  = [12, 24, 48]
# grid_size  = [24, 12, 6]
batch_size = 4
patience = 100  # Stop if no improvement after 10 epochs

in_channel_num = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = model_scratch.Model(in_channel_num).to(device)

# model = model_multiscales.Model(in_channel_num).to(device)
model = model_multiscales.Model(in_channel_num).to(device)
# model = retinanet_resnet50fpn.RetinaNet3DAnchorFree(in_channel_num).to(device)

# Define optimizer: Adam is a popular choice for deep learning tasks
optimizer = optim.Adam(model.parameters(), lr=0.0001)
# optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9, weight_decay=0.0005)

# Scheduler to decrease learning rate every 10 epochs by a factor of 0.1

# Define the learning rate scheduler
def lr_lambda(epoch):
    if epoch < 30: #50
        return 1.0  # Keep the learning rate as is (0.01)
    elif epoch < 50: #75
        return 0.001 / 0.01  # Reduce the learning rate to 0.001
    else:
        return 0.0001 / 0.01  # Reduce the learning rate to 0.0001

# Scheduler that uses the above lambda function
scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

# Early stopping parameters
best_val_loss = float('inf')  # Start with the worst possible loss
epochs_no_improve = 0  # Counter for how many epochs since the last improvement

train_loss_records=[]
val_loss_records=[]
best_val_loss = 1000
for epoch in range(num_epochs):
    for param_group in optimizer.param_groups:
        print(f"Learning rate: {param_group['lr']}")
    print(f"Epoch [{epoch}/{num_epochs}] ")
    # epoch=0
    # Set training dataset
    data_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['data'].astype(np.float32)
    data_tmp = data_tmp[:,np.newaxis,...]
    gt_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['label'].astype(np.uint8)
    gt_tmp = gt_tmp[:,np.newaxis,...]

    augmented_data, augmented_label = data_augmentation.get_data(data_tmp,
                                   gt_tmp,
                                   voi_size = voi_size,
                                   augmentation_num = augmentation_num,
                                   shift_max = 32,
                                   do_zoom=False,
                                   do_rotation90=True,
                                   shuffle=True)
    augmented_data = augmented_data.astype(np.float32)
    # augmented_label = augmented_label>0.5
    
    del data_tmp, gt_tmp
    
    # bboxes = np.array([extract_single_object_bbox(cc[0,...]) for cc in augmented_label])
    training_dataset = Custom3DDatasetFromNumpy_multiscale(augmented_data, augmented_label, grid_size=grid_size)
    training_loader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)
    
    
    # training

    # Initialize accumulators 
    total_loss_epoch = 0.0
    conf_loss_epoch = 0.0
    coord_loss_epoch = 0.0
    dims_loss_epoch = 0.0
    num_batches = len(training_loader)
    
    model.train()
    
    for batch_idx, (data, label_positions, label_classifications) in enumerate(training_loader):
        data = data.to(device)  # Send input data to device
        label_positions = [i.to(device) for i in label_positions]  # i = scales, Send position labels to device [batch, 12, 12, 12, poss]
        label_classifications = [i.to(device) for i in label_classifications]  # i = scales,  Send classification labels to device
        
        optimizer.zero_grad()  # Clear previous gradients
        
        # Forward pass through the model
        output_classifications, output_positions = model(data)
        
        # Convert outputs and targets to the correct format
        predictions = {
            'conf_preds': output_classifications,  # Adjust based on your output format
            'bbox_preds': output_positions  # Adjust based on your output format
        }
        targets = {
            'conf_targets': label_classifications,
            'bbox_targets': label_positions
        }
        
        # Compute the loss
        total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale(predictions, targets, 3)
        
        # Backpropagation
        total_loss.backward() 
        optimizer.step()  # Update model parameters
    
        # Accumulate losses for the epoch
        total_loss_epoch += total_loss.item()  # Convert to scalar and accumulate
        conf_loss_epoch += conf_loss.item()  # Accumulate confidence loss
        coord_loss_epoch += loss_coord.item()  # Accumulate coordinate loss
        dims_loss_epoch += loss_dims.item()  # Accumulate dimension loss
    
    # Compute average losses for the epoch
    avg_total_loss = total_loss_epoch / num_batches
    avg_conf_loss = conf_loss_epoch / num_batches
    avg_loss_coord = coord_loss_epoch / num_batches
    avg_loss_dims = dims_loss_epoch / num_batches
   
    
    # Optionally, print or save the losses
    print(f"training - Avg Total Loss: {avg_total_loss:.4f}, ")
    
    # Optionally, record to a file
    record_loss(train_loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, 
                file_path=join(root_output, "training_losses.xlsx"))
    

    # Update the learning rate according to the scheduler
    scheduler.step()  # Update learning rate based on epoch number
    
    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # Clear unused memory and free GPU memory
    # torch.cuda.empty_cache()
    del augmented_data, augmented_label
    # gc.collect()

    # ============================================
    #=============   VALIDATING   =================
    data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
    data_tmp = data_tmp[:,np.newaxis,...]
    gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
    gt_tmp = gt_tmp[:,np.newaxis,...]
    
    augmented_data, augmented_label = data_augmentation.get_data(data_tmp,
                                   gt_tmp,
                                   voi_size = voi_size,
                                   augmentation_num = 0,
                                   shuffle=False)
    augmented_data = augmented_data.astype(np.float32)
    # augmented_label = augmented_label>0.5
    
    del data_tmp, gt_tmp
    
    validation_dataset = Custom3DDatasetFromNumpy_multiscale(augmented_data, augmented_label, grid_size=grid_size)
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False)
    
    
    # Initialize accumulators
    total_loss_epoch = 0.0
    conf_loss_epoch = 0.0
    coord_loss_epoch = 0.0
    dims_loss_epoch = 0.0
    num_batches_val = len(validation_dataset)
    model.eval()
    
    for batch_idx, (data, label_positions, label_classifications) in enumerate(validation_loader):
        with torch.no_grad():  # Disable gradient calculation for validation
            data = data.to(device)
            label_positions = [i.to(device) for i in label_positions]  # i = scales, Send position labels to device [batch, 12, 12, 12, poss]
            label_classifications = [i.to(device) for i in label_classifications]  # i = scales,  Send classification labels to device
            
        output_classifications, output_positions = model(data)
        # Compute validation losses
        # Convert outputs and targets to the correct format
        predictions = {
            'conf_preds': output_classifications,  # Adjust based on your output format
            'bbox_preds': output_positions  # Adjust based on your output format
        }
        
        targets = {
            'conf_targets': label_classifications,
            'bbox_targets': label_positions
        }
        
        # Calculate the number of positive examples (cells with objects)
        
        # Compute the loss
        total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale(predictions, targets, 3)
    
        # Accumulate losses for the epoch        # Accumulate losses for the epoch
        total_loss_epoch += total_loss.item()  # Convert to scalar and accumulate
        conf_loss_epoch += conf_loss.item()  # Accumulate confidence loss
        coord_loss_epoch += loss_coord.item()  # Accumulate coordinate loss
        dims_loss_epoch += loss_dims.item()  # Accumulate dimension loss
    
    # Compute average losses for the epoch
    avg_val_total_loss = total_loss_epoch / num_batches
    avg_total_loss = total_loss_epoch / num_batches
    avg_conf_loss = conf_loss_epoch / num_batches
    avg_loss_coord = coord_loss_epoch / num_batches
    avg_loss_dims = dims_loss_epoch / num_batches
    # Optionally, print or save the losses
    print(f" Validation => - Avg Total Loss: {avg_val_total_loss:.4f}, ")
    
    # Optionally, record to a file
    record_loss(val_loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, 
                file_path=join(root_output, "val_losses.xlsx"))

    # Early stopping check
    if avg_val_total_loss < best_val_loss:
        best_val_loss = avg_val_total_loss
        epochs_no_improve = 0  # Reset the counter if improvement
        torch.save(model.state_dict(), join(root_output, "best_model.pth"))
    else:
        epochs_no_improve += 1

    if epochs_no_improve == patience:
        print("Early stopping triggered.")
        break  # Exit the training loop

    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # Clear unused memory and free GPU memory
    # torch.cuda.empty_cache()
    del augmented_data, augmented_label
    # gc.collect()

# '''
# ===================================================================================
# clarify if the normalized bounding box is correct, and predict using a trained model
# ===================================================================================
# '''

# root_npz = r'D:\tmp\lung_cad_npz_data'
# root_output = r'D:\Repositories\yoloDet\nodule_focalloss_resnet'
# data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
# data_tmp = data_tmp[:,np.newaxis,...]
# gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
# gt_tmp = gt_tmp[:,np.newaxis,...]

# voi_size = 96
# grid_size  = 12
# data_tmp, gt_tmp = data_augmentation.get_data(data_tmp,
#                                 gt_tmp,
#                                 voi_size = voi_size,
#                                 augmentation_num = 0,
#                                 shuffle=False)

# in_channel_num = 1
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = model_scratch.Model(in_channel_num).to(device)
# model.load_state_dict(torch.load(join(root_output, "best_model.pth")))
# model.eval()


# coba = gt_tmp[0][0]  # one mask
# real_bbx = extract_real_center_from_mask(coba) # extract real box
# normalized_bboxes = [normalize_bounding_box_center(bbox,  voi_size) for bbox in real_bbx] # norm box
# position_gt, classification_gt = center_create_3d_grid_gt_separate(normalized_bboxes, grid_size=grid_size) # extract grid from norm box

# # confirm reverse flow - gird-> norm box -> real box
# # start_pos = [0,0,0]
# # normalized_bboxes2,confs = reverse_grid_to_normalized_bbox(position_gt, classification_gt, grid_size=grid_size)
# # real_bbx2 = reverse_normalized_bbox_to_real_bbox(normalized_bboxes2, mask_shape=(voi_size, voi_size, voi_size))
#   #--->>>> reverse result is same to the original input.... >>> PROVEN << ======

# #===== >> now we predict  <<===========
# thres = 0.1
# with torch.no_grad():
#     patch = torch.from_numpy(data_tmp[0])
#     classification_output, position_output  = model(patch.unsqueeze(0).to(device,dtype=torch.float))
#     position_output = position_output[0].cpu().numpy().squeeze()
#     classification_output = classification_output[0].cpu().numpy().squeeze()
#     # reverse process 
# position_output = np.transpose(position_output, (1, 2, 3, 0))  # New shape: (12, 12, 12, 6)
# normalized_bboxes_hasil,convs = reverse_grid_to_normalized_bbox(position_output, classification_output, grid_size=grid_size, thres = thres)
# real_bbx_hasil = reverse_normalized_bbox_to_real_bbox(normalized_bboxes_hasil, mask_shape=(voi_size, voi_size, voi_size))


