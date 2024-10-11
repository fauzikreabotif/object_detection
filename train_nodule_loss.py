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

def normalize_bounding_box(bbox, mask_shape):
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

def get_normalized_bounding_boxes(mask):
    """
    Extract and normalize bounding boxes from a 3D labeled mask.
    
    Args:
        mask (np.ndarray): A 3D labeled mask where non-zero values represent the region of interest.
        
    Returns:
        List of tuples: Each tuple contains normalized bounding box coordinates (center_z, center_y, center_x, depth, height, width).
    """
    bounding_boxes = extract_bounding_boxes_from_mask(mask)
    mask_shape = mask.shape
    
    normalized_bboxes = [normalize_bounding_box(bbox, mask_shape) for bbox in bounding_boxes]
    
    return normalized_bboxes

def create_3d_grid_gt_separate(norm_bboxes, grid_size=12):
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


class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2, reduction='mean'):
        """
        :param alpha: Weighting factor for the class imbalance
        :param gamma: Focusing parameter that reduces the loss contribution from easy examples
        :param reduction: Specifies the reduction to apply to the output ('mean', 'sum', 'none')
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Sigmoid activation for binary classification
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)  # Probability of the target class
        F_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss
        


# Initialize the loss functions
bce_loss = nn.BCELoss()
mse_loss = nn.MSELoss()

def compute_loss(predictions, targets, num_positive_examples):
    """
    Compute the combined confidence and regression losses.
    
    Args:
        predictions (dict): Dictionary containing 'conf_preds' (predicted confidences) 
                            and 'bbox_preds' (predicted bounding boxes).
        targets (dict): Dictionary containing 'conf_targets' (true confidences) 
                        and 'bbox_targets' (true bounding boxes).
        num_positive_examples (int): Number of positive examples (cells with objects).
    
    Returns:
        total_loss (torch.Tensor): The total loss combining confidence and regression losses.
    """
    # Extract predictions and targets
    conf_preds = predictions['conf_preds']  # (batch_size, num_grid_cells)
    conf_targets = targets['conf_targets']  # (batch_size, num_grid_cells)
    
    bbox_preds = predictions['bbox_preds']  # (batch_size, num_grid_cells, num_bbox_params)
    bbox_targets = targets['bbox_targets']  # (batch_size, num_grid_cells, num_bbox_params)
    
    
    # Confidence Loss
    # Use binary cross-entropy for positive and negative examples
    pos_mask = conf_targets > 0  # Mask for positive examples
    neg_mask = conf_targets == 0  # Mask for negative examples


    # Confidence Loss for positive examples (cells with objects)
    conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask])
    
    # Confidence Loss for negative examples (cells without objects)
    conf_loss_neg = bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])
    
    # Total confidence loss
    conf_loss = conf_loss_pos + 0.5 * num_positive_examples * conf_loss_neg
    
    
    
    # Flatten masks and predictions/targets for regression loss calculation
    bbox_preds_flat = bbox_preds.reshape(-1, bbox_preds.size(1))  # Flatten for indexing
    bbox_targets_flat = bbox_targets.reshape(-1, bbox_targets.size(1))  # Flatten for indexing
    pos_mask_flat = pos_mask.reshape(-1)  # Flatten mask
    
    # Regression Loss (MSE) for positive examples
    reg_loss = 5 * num_positive_examples * mse_loss(
        bbox_preds_flat[pos_mask_flat], 
        bbox_targets_flat[pos_mask_flat]
    )
    
    # Total Loss
    total_loss = conf_loss + reg_loss
    
    return total_loss


def compute_loss_yolo(predictions, targets, num_positive_examples):
    # Initialize the loss functions
    bce_loss = nn.BCELoss(reduction='sum')  # Binary cross-entropy for confidence
    mse_loss = nn.MSELoss(reduction='sum')  # Mean squared error for regression

    # Define lambda values as per YOLO design
    lambda_coord = 5   # Weight for bounding box coordinate loss
    lambda_noobj = 0.5  # Weight for no-object confidence loss
    
    # Extract predictions and targets
    conf_preds = predictions['conf_preds']  # (batch_size, 1, 12, 12, 12)
    conf_targets = targets['conf_targets']  # (batch_size, 1, 12, 12, 12)
    
    bbox_preds = predictions['bbox_preds']  # (batch_size, 6, 12, 12, 12)
    bbox_targets = targets['bbox_targets']  # (batch_size, 6, 12, 12, 12)
    
    # Masks for positive and negative examples
    pos_mask = conf_targets > 0  # Mask for positive examples (cells containing objects)
    neg_mask = conf_targets == 0  # Mask for negative examples (cells without objects)

    # 1. Confidence Loss
    # Confidence loss for positive examples (cells with objects)
    conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask])
    
    # Confidence loss for negative examples (cells without objects), scaled by lambda_noobj
    conf_loss_neg = lambda_noobj * bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])
    
    # Total confidence loss is a sum of both
    conf_loss = conf_loss_pos + conf_loss_neg
    
    # 2. Bounding Box Loss (for cells with objects only)
    # Flatten masks and predictions/targets for regression loss calculation
    bbox_preds_flat = bbox_preds.reshape(-1, bbox_preds.size(1))  # Flatten for indexing
    bbox_targets_flat = bbox_targets.reshape(-1, bbox_targets.size(1))  # Flatten for indexing
    pos_mask_flat = pos_mask.reshape(-1)  # Flatten mask
    
    # Split bbox_preds and bbox_targets into center coordinates and dimensions
    pred_centers = bbox_preds_flat[pos_mask_flat, :3]  # Predicted center coordinates (x, y, z)
    target_centers = bbox_targets_flat[pos_mask_flat, :3]  # Ground truth center coordinates
    
    pred_dims = bbox_preds_flat[pos_mask_flat, 3:]  # Predicted dimensions (w, h, d)
    target_dims = bbox_targets_flat[pos_mask_flat, 3:]  # Ground truth dimensions
    
    # Coordinate loss (MSE) for center coordinates
    loss_coord = lambda_coord * mse_loss(pred_centers, target_centers)
    
    # Dimension loss (MSE with square root) for width, height, and depth
    loss_dims = lambda_coord * mse_loss(torch.sqrt(pred_dims), torch.sqrt(target_dims))
    
    # Total regression loss is the sum of coordinate and dimension losses
    reg_loss = loss_coord + loss_dims
    
    # 3. Total Loss
    total_loss = conf_loss + reg_loss
    
    # Normalize the loss by the number of positive examples to avoid large loss values
    if num_positive_examples > 0:
        total_loss = total_loss / num_positive_examples
    else:
        total_loss = torch.tensor(0.0, device=total_loss.device)  # Avoid division by zero
    
    return total_loss

# precision, recall, f1_score = compute_metrics(pred_boxes, true_boxes)
# print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1 Score: {f1_score:.4f}")

# os.chdir(r'D:\Bleeding_Codes\bleeding_detection\utils')
os.chdir(r'D:\Repositories\yoloDet')
import data_augmentation
# os.chdir('/mnt/d/Repositories/yoloDet')
import model_scratch


root_npz = r'D:\tmp\lung_cad_npz_data'
root_output = r'D:\Repositories\yoloDet\n_newloss_resnet_sgd'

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
augmentation_num = 2
voi_size = 96
grid_size  = 12
batch_size = 4
patience = 10  # Stop if no improvement after 10 epochs




# Weight for position and classification loss
# lambda_pos = 7
# lambda_cls = 1
# Define the position loss (regression loss) - Smooth L1 Loss or MSE Loss
position_loss_fn = nn.MSELoss()  # You can also use nn.MSELoss()
# Define the classification loss (binary cross-entropy)
classification_loss_fn = nn.BCELoss()  # nn.CrossEntropyLoss() ->For multi classification
# classification_loss_fn = FocalLoss(alpha=1, gamma=2, reduction='mean')

in_channel_num = 1
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model_scratch.Model(in_channel_num).to(device)

# Define optimizer: Adam is a popular choice for deep learning tasks
# optimizer = optim.Adam(model.parameters(), lr=0.0001)
optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0005)

# Scheduler to decrease learning rate every 10 epochs by a factor of 0.1
# scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

# Early stopping parameters
best_val_loss = float('inf')  # Start with the worst possible loss
epochs_no_improve = 0  # Counter for how many epochs since the last improvement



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
    
    augmented_data, augmented_label = data_augmentation.get_data(data_train,
                                   gt_train,
                                   voi_size = voi_size,
                                   augmentation_num = augmentation_num,
                                   shift_max = 32,
                                   do_zoom=False,
                                   do_rotation90=True,
                                   shuffle=True)
    augmented_data = augmented_data.astype(np.float32)
    augmented_label = augmented_label>0.5

    # bboxes = np.array([extract_single_object_bbox(cc[0,...]) for cc in augmented_label])
    
    training_dataset = Custom3DDatasetFromNumpy(augmented_data, augmented_label, grid_size=grid_size)
    training_loader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)
    
    
    # training
    
    # Initialize accumulators
    total_loss_epoch = 0.0
    position_loss_epoch = 0.0
    classification_loss_epoch = 0.0
    num_batches = len(training_loader)
    
    model.train()
    for batch_idx, (data, label_position, label_classification) in enumerate(training_loader):
        print(batch_idx)
        
        # label_position = np.array(label_position.cpu())
        # label_classification = np.array(label_classification.cpu()) 
        
        label_position = np.transpose(np.array(label_position), (0, 4, 1, 2, 3))
        label_classification = np.transpose(np.array(label_classification), (0, 4, 1, 2, 3))
        
        mask = label_classification > 0
        #mask = mask.flatten()
        mask = mask.reshape(-1,) 
        label_position_flat = label_position.reshape(1, 6)
        cc=label_position_flat[mask,:]
        
        
        
        
        
        data = data.to(device)  # Send input data to device
        label_position = label_position.to(device)  # Send position labels to device [batch, 12, 12, 12, poss]
        label_position = label_position.permute(0, 4, 1, 2, 3) # [batch, poss, 12, 12, 12]
        label_classification = label_classification.to(device)  # Send classification labels to device
        label_classification = label_classification.permute(0, 4, 1, 2, 3)
        
        optimizer.zero_grad()  # Clear previous gradients
        # Now you can pass data and labels into your model
        output_classification, output_position = model(data)
        
        # Convert outputs and targets to the correct format
        predictions = {
            'conf_preds': output_classification[0],  # Adjust based on your output format
            'bbox_preds': output_position[0]  # Adjust based on your output format
        }
        
        targets = {
            'conf_targets': label_classification,
            'bbox_targets': label_position
        }
        
        # Calculate the number of positive examples (cells with objects)
        num_positive_examples = (label_classification > 0.5).sum().item()
        
        # Compute the loss
        total_loss = compute_loss_yolo(predictions, targets, num_positive_examples)

        
        total_loss.backward() # Backpropagation
        optimizer.step()  # Update model parameters
    
        # Accumulate losses for the epoch
        total_loss_epoch += total_loss.item()  # Convert to scalar and accumulate
        
    
    
    # Compute average losses for the epoch
    avg_total_loss = total_loss_epoch / num_batches
   
    
    # Optionally, print or save the losses
    print(f"Epoch [{epoch}/{num_epochs}] - Avg Total Loss: {avg_total_loss:.4f}, ")
    
    # Optionally, record to a file
    record_loss(train_loss_records, epoch, avg_total_loss, file_path=join(root_output, "training_losses.xlsx"))
    
    # del data_tmp, gt_tmp, augmented_data, augmented_label
    del augmented_data, augmented_label
    # ============================================
    #=============   VALIDATING   =================
    # data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
    # data_tmp = data_tmp[:,np.newaxis,...]
    # gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
    # gt_tmp = gt_tmp[:,np.newaxis,...]
    
    augmented_data, augmented_label = data_augmentation.get_data(data_val,
                                   gt_val,
                                   voi_size = voi_size,
                                   augmentation_num = 0,
                                   shuffle=False)
    augmented_data = augmented_data.astype(np.float32)
    augmented_label = augmented_label>0.5
    
    validation_dataset = Custom3DDatasetFromNumpy(augmented_data, augmented_label, grid_size=grid_size)
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False)
    
    
    # Initialize accumulators
    total_val_loss = 0.0
    position_val_loss = 0.0
    classification_val_loss = 0.0
    num_batches_val = len(validation_dataset)
    model.eval()
    
    for batch_idx, (data, label_position, label_classification) in enumerate(validation_loader):
        with torch.no_grad():  # Disable gradient calculation for validation
            data, label_position, label_classification = data.to(device), label_position.to(device), label_classification.to(device)
    
            label_position = label_position.to(device)  # Send position labels to device [batch, 12, 12, 12, poss]
            label_position = label_position.permute(0, 4, 1, 2, 3) # [batch, poss, 12, 12, 12]
            label_classification = label_classification.to(device)  # Send classification labels to device
            label_classification = label_classification.permute(0, 4, 1, 2, 3)

        output_classification, output_position = model(data)
        # Compute validation losses
        # Convert outputs and targets to the correct format
        predictions = {
            'conf_preds': output_classification[0],  # Adjust based on your output format
            'bbox_preds': output_position[0]  # Adjust based on your output format
        }
        
        targets = {
            'conf_targets': label_classification,
            'bbox_targets': label_position
        }
        
        # Calculate the number of positive examples (cells with objects)
        num_positive_examples = (label_classification > 0.5).sum().item()
        
        # Compute the loss
        total_loss = compute_loss(predictions, targets, num_positive_examples)
    
        # Accumulate losses for the epoch
        total_loss_epoch += total_loss.item()  # Convert to scalar and accumulate
    
    # Compute average losses for the epoch
    avg_val_total_loss = total_loss_epoch / num_batches
    
    # Optionally, print or save the losses
    print(f" Validation => - Avg Total Loss: {avg_val_total_loss:.4f}, ")
    
    # Optionally, record to a file
    record_loss(val_loss_records, epoch, avg_val_total_loss, file_path=join(root_output, "val_losses.xlsx"))
    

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
    del augmented_data, augmented_label


'''
===================================================================================
clarify if the normalized bounding box is correct, and predict using a trained model
===================================================================================
'''
# def reverse_grid_to_normalized_bbox(position, classification, grid_size=12, thres=0.5):
#     """
#     Reverse from grid predictions to normalized bounding boxes.
    
#     Args:
#         position: Tensor of size (grid_size, grid_size, grid_size, 6) for position regression.
#         classification: Tensor of size (grid_size, grid_size, grid_size, 1) for classification.
#         grid_size: Number of cells in each dimension (e.g., 12 for a 12x12x12 grid).
#         thres: Threshold for classification confidence.
        
#     Returns:
#         List of tuples: Each tuple contains normalized bounding box coordinates (center_z, center_y, center_x, depth, height, width).
#         List of confidences for each bounding box.
#     """
#     norm_bboxes = []
#     confidents = []
    
#     # Loop through the grid cells
#     for z in range(grid_size):
#         for y in range(grid_size):
#             for x in range(grid_size):
#                 # Check if the grid cell contains an object
#                 if classification[z, y, x] > thres:
#                     # Extract the position and size from position
#                     center_z, center_y, center_x, depth, height, width = position[z, y, x]
                    
#                     # Convert grid cell indices to normalized center coordinates
#                     norm_center_z = (z + center_z) / grid_size
#                     norm_center_y = (y + center_y) / grid_size
#                     norm_center_x = (x + center_x) / grid_size
                    
#                     # Append the normalized bounding box
#                     norm_bboxes.append((norm_center_z, norm_center_y, norm_center_x, depth, height, width))
#                     confidents.append(classification[z, y, x])
    
#     return norm_bboxes, confidents

# def reverse_normalized_bbox_to_real_bbox(norm_bboxes, mask_shape):
#     """
#     Convert normalized bounding boxes back to real bounding boxes.
    
#     Args:
#         norm_bboxes (list): List of normalized bounding boxes (center_z, center_y, center_x, depth, height, width).
#         mask_shape (tuple): The shape of the mask (depth, height, width).
        
#     Returns:
#         List of tuples: Each tuple contains real-world bounding box coordinates (zmin, ymin, xmin, zmax, ymax, xmax).
#     """
#     real_bboxes = []
#     D, H, W = mask_shape
    
#     for bbox in norm_bboxes:
#         center_z, center_y, center_x, depth, height, width = bbox
        
#         # Convert center and size to real-world coordinates
#         real_center_z = center_z * D
#         real_center_y = center_y * H
#         real_center_x = center_x * W
#         real_depth = depth * D
#         real_height = height * H
#         real_width = width * W
        
#         # Calculate the real bounding box coordinates
#         zmin = real_center_z - real_depth / 2
#         ymin = real_center_y - real_height / 2
#         xmin = real_center_x - real_width / 2
#         zmax = real_center_z + real_depth / 2
#         ymax = real_center_y + real_height / 2
#         xmax = real_center_x + real_width / 2
        
#         # Append the real-world bounding box
#         real_bboxes.append((zmin, ymin, xmin, zmax, ymax, xmax))
    
#     return real_bboxes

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
# real_bbx = extract_bounding_boxes_from_mask(coba) # extract real box
# normalized_bboxes = [normalize_bounding_box(bbox,  [voi_size,voi_size,voi_size]) for bbox in real_bbx] # norm box
# position_gt, classification_gt = create_3d_grid_gt_separate(normalized_bboxes, grid_size=grid_size) # extract grid from norm box

# # confirm reverse flow - gird-> norm box -> real box
# start_pos = [0,0,0]
# normalized_bboxes2,confs = reverse_grid_to_normalized_bbox(position_gt, classification_gt, grid_size=grid_size)
# real_bbx2 = reverse_normalized_bbox_to_real_bbox(normalized_bboxes2, mask_shape=(voi_size, voi_size, voi_size))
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


