

# -*- coding: utf-8 -*-
"""
Created on Wed Sep 11 11:43:53 2024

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
import yaml
import argparse
from scipy.ndimage import find_objects
import torch.nn.init as init

os.chdir(r'D:\Repositories\yoloDet')
import data_augmentation

def init_weights(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv3d):
            # Xavier/Glorot initialization for Conv3D layers
            init.xavier_normal_(module.weight)
            if module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm3d):
            # Initialize batch normalization parameters
            init.ones_(module.weight)  # Set gamma to 1
            init.zeros_(module.bias)   # Set beta to 0
        elif isinstance(module, nn.Linear):
            # Xavier/Glorot initialization for Linear layers (if applicable)
            init.xavier_normal_(module.weight)
            if module.bias is not None:
                init.zeros_(module.bias)
def createLeakyReLU (negative_slope=0.01, inplace=False):
    '''
    This function creates a LeakyReLU activation function with the given negative slope and inplace parameters.
    '''
    return nn.LeakyReLU(negative_slope=negative_slope, inplace=inplace)

class SingleConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(SingleConv, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, 
                              stride=stride, padding=padding, bias=False)
        self.batchnorm = nn.BatchNorm3d(out_channels)
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01, inplace=False)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.batchnorm(x)
        x = self.leaky_relu(x)
        return x

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(DoubleConv, self).__init__()
        self.SingleConv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.SingleConv2 = SingleConv(out_channels, out_channels)

    def forward(self, x):
        x = self.SingleConv1(x)
        x = self.SingleConv2(x)
        return x

class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResNetBlock, self).__init__()
        self.Conv1 = SingleConv(in_channels, out_channels, stride=stride)
        self.Conv2 = SingleConv(out_channels, out_channels)
        self.Conv3 = SingleConv(out_channels, out_channels)
        self.non_linearity = createLeakyReLU()
        
    def forward(self, x):
        out = self.Conv1(x)
        residual = out
        # Residual block
        out = self.Conv2(out)
        out = self.Conv3(out)
        out += residual
        out = self.non_linearity(out)
        return out

class Encoder(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(Encoder, self).__init__()
        # self.basic_module = DoubleConv(in_channels, out_channels, stride=stride)
        self.basic_module = ResNetBlock(in_channels, out_channels, stride=stride)
        
    def forward(self, x):
        x = self.basic_module(x)
        return x

class CNNBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(CNNBlock, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn = nn.BatchNorm3d(out_channels)
        self.leaky = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.leaky(x)
        return x
    
#======= Anedet  ================
class DetectionHead_D(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DetectionHead_D, self).__init__()
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, 1 , kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, 4, kernel_size=1, bias=True)

    def forward(self, x):
        x = self.pred(x)
        confidence = self.conv_confidence(x).reshape(x.shape[0], 1, x.shape[2], x.shape[3], x.shape[4]).permute(0, 2, 3, 4, 1).contiguous()  # (batch_size, 1)
        
        # Regression output (center_x, center_y, center_z, width, height, depth)
        regression = self.conv_regression(x).reshape(x.shape[0], 4, x.shape[2], x.shape[3], x.shape[4]).permute(0, 2, 3, 4, 1).contiguous() # regression parameters  # (batch_size, 6)
        
        # Apply sigmoid for classification to keep them in [0, 1]
        confidence = torch.sigmoid(confidence)
        
        # Apply sigmoid for center coordinates to keep them in [0, 1]
        center = torch.sigmoid(regression[:, :, :, :, :3])
        
        # Apply softplus for size dimensions to ensure positive values
        size = torch.exp(regression[:, :, :, :, 3:])
        # size = torch.nn.functional.softplus(regression[:, :, :, :, 3:])
        # size = regression[:, 3:, :, :, :]
        # Concatenate center and size
        regression = torch.cat([center, size], dim=4)
        
        return confidence, regression

class Model_anedet(nn.Module):
    def __init__(self, in_channel_num):
        super(Model_anedet, self).__init__()
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride= 1),
            Encoder(64, 128, stride= 2),
            Encoder(128, 256, stride= 2),
            Encoder(256, 512, stride= 2)
        ])
        
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D(512, 256)
            # DetectionHead_linier(512, 256)
        ])
        
        # Initialize weights after defining the layers
        init_weights(self)
    def forward(self, x):
        for encoder in self.encoders:
            x = encoder(x)
        
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
            
        return confidences, regressions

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
    
def normalize_bounding_box_center_radius(bbox, mask_shape):
    """
    Normalize bounding box coordinates and calculate the longest distance from the center as the radius.
    
    Args:
        bbox (tuple): Bounding box in the format (center_z, center_y, center_x, depth, height, width).
        mask_shape (tuple): Shape of the mask as (D, H, W).
        
    Returns:
        tuple: Normalized bounding box as (center_x, center_y, center_z, radius).
    """
    # Ensure mask_shape is (D, H, W)
    if len(mask_shape) != 3:
        raise ValueError("mask_shape must have exactly 3 dimensions (D, H, W).")
    
    # Unpack the bounding box and mask dimensions
    center_z, center_y, center_x, depth, height, width = bbox
    D, H, W = mask_shape
    
    # Normalize the center coordinates by the dimensions of the mask
    center_x = center_x / W
    center_y = center_y / H
    center_z = center_z / D
    
    # Calculate the 8 corners of the bounding box
    corners = [
        (center_x - width / 2.0, center_y - height / 2.0, center_z - depth / 2.0),
        (center_x - width / 2.0, center_y - height / 2.0, center_z + depth / 2.0),
        (center_x - width / 2.0, center_y + height / 2.0, center_z - depth / 2.0),
        (center_x - width / 2.0, center_y + height / 2.0, center_z + depth / 2.0),
        (center_x + width / 2.0, center_y - height / 2.0, center_z - depth / 2.0),
        (center_x + width / 2.0, center_y - height / 2.0, center_z + depth / 2.0),
        (center_x + width / 2.0, center_y + height / 2.0, center_z - depth / 2.0),
        (center_x + width / 2.0, center_y + height / 2.0, center_z + depth / 2.0)
    ]
    
    # Compute the distances from the center to each corner
    distances = []
    for corner in corners:
        corner_x, corner_y, corner_z = corner
        distance = np.sqrt((corner_x - center_x)**2 + 
                           (corner_y - center_y)**2 + 
                           (corner_z - center_z)**2)
        distances.append(distance)
    
    # The radius is the maximum distance
    radius = max(distances)
    
    return center_x, center_y, center_z, radius


def center_create_3d_grid_gt_separate_radius(norm_bboxes, grid_size=12):
    """
    Create ground truth tensors for regression (center, radius) and classification (object existence).
    
    Args:
        norm_bboxes: Normalized bounding boxes -> [(center_z, center_y, center_x, radius)].
        grid_size: Number of cells in each dimension (e.g., 12 for a 12x12x12 grid).
    
    Returns:
        Two ground truth tensors:
        - position_gt: Tensor of size (grid_size, grid_size, grid_size, 4) for regression (center_z, center_y, center_x, radius).
        - classification_gt: Tensor of size (grid_size, grid_size, grid_size, 1) for classification (object existence: 1 or 0).
    """
    position_gt = np.zeros((grid_size, grid_size, grid_size, 4))  # Center and radius
    classification_gt = np.zeros((grid_size, grid_size, grid_size, 1))  # Object existence

    for bbox in norm_bboxes:
        center_z, center_y, center_x, radius = bbox
        
        grid_cell_z = int(center_z * grid_size)
        grid_cell_y = int(center_y * grid_size)
        grid_cell_x = int(center_x * grid_size)
        
        grid_cell_z = min(grid_cell_z, grid_size - 1)
        grid_cell_y = min(grid_cell_y, grid_size - 1)
        grid_cell_x = min(grid_cell_x, grid_size - 1)
        
        # Fill the position ground truth
        position_gt[grid_cell_z, grid_cell_y, grid_cell_x] = [center_z, center_y, center_x, radius]
        
        # Fill the classification ground truth
        classification_gt[grid_cell_z, grid_cell_y, grid_cell_x] = 1
    
    return position_gt, classification_gt
    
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
        position_gt_tensors = []; classification_gt_tensors = []
        for i_sc in range(len(self.grid_size)):
            if np.sum(mask) == 0:  # Check if this is a negative sample (no object in the mask)
                # For negative samples, we set the ground truth tensors accordingly:
                position_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 6))  # All zeros for position
                classification_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 1))  # All zeros for classification
            else:
                # For positive samples (with objects):
                real_bbx = extract_real_center_from_mask(mask)  # Extract bounding boxes
                normalized_bboxes = [normalize_bounding_box_center_radius(bbox, mask.shape) for bbox in real_bbx]  # Normalize bboxes
                
                position_gt, classification_gt = center_create_3d_grid_gt_separate_radius(normalized_bboxes, grid_size=self.grid_size[i_sc])  # Create ground truth
                if np.max(classification_gt)==0:
                    print('-_- i founded!')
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
    
def compute_loss_yolo_multiscale_rd(predictions, targets, scales, balance=[1.0, 0.5, 0.25]):
    # Initialize the loss functions
    scale_weights = balance
    bce_loss = nn.BCELoss()  # Binary cross-entropy for confidence
    mse_loss = nn.MSELoss()  # Mean squared error for regression (centers and radius)

    # Define lambda values as per YOLO design
    lambda_coord = 5    # Weight for bounding box coordinate loss
    lambda_noobj = 0.5  # Weight for no-object confidence loss
    
    total_loss, total_conf_loss, total_coord_loss, total_radius_loss = 0, 0, 0, 0

    # Loop through each scale
    for scale_idx in range(scales):
        # Extract predictions and targets for the current scale
        conf_preds = predictions['conf_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        conf_targets = targets['conf_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        
        bbox_preds = predictions['bbox_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 4)
        bbox_targets = targets['bbox_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 4)
        
        assert not torch.isnan(conf_preds).any(), "NaN detected in confidence predictions"
        assert not torch.isnan(conf_targets).any(), "NaN detected in confidence targets"
        assert not torch.isinf(conf_preds).any(), "Inf detected in confidence predictions"
        assert not torch.isinf(conf_targets).any(), "Inf detected in confidence targets"
        
        # Masks for positive and negative examples
        pos_mask = conf_targets > 0  # Mask for positive examples (cells containing objects)
        neg_mask = conf_targets == 0  # Mask for negative examples (cells without objects)
        num_positive_examples = pos_mask.sum().float()
        
        conf_preds = conf_preds.to(device)
        conf_targets = conf_targets.to(device)
        neg_mask = neg_mask.to(device)
        # print(conf_preds.shape)
        # print(conf_targets.shape)
        # print(neg_mask.shape)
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
            
            pred_radius = bbox_preds_flat[pos_mask_flat, 3]  # Predicted radius
            target_radius = bbox_targets_flat[pos_mask_flat, 3]  # Ground truth radius
            
            # Coordinate loss
            loss_coord = lambda_coord * mse_loss(pred_centers, target_centers)
            
            # Radius loss (square root to stabilize gradients for larger radii)
            # loss_radius = lambda_coord * mse_loss(pred_radius, target_radius)
            loss_radius = lambda_coord * mse_loss(torch.sqrt(pred_radius), torch.sqrt(target_radius))
            
            # Total regression loss
            reg_loss = loss_coord + loss_radius
        else:
            reg_loss = torch.tensor(0.0, device=conf_loss.device)
            loss_coord = torch.tensor(0.0, device=conf_loss.device)
            loss_radius = torch.tensor(0.0, device=conf_loss.device)

        # 3. Accumulate total losses across all scales
        scale_loss = scale_weights[scale_idx] * (conf_loss + reg_loss)
        total_loss += scale_loss
        total_conf_loss += scale_weights[scale_idx] * conf_loss
        total_coord_loss += scale_weights[scale_idx] * loss_coord
        total_radius_loss += scale_weights[scale_idx] * loss_radius

    # Normalize the total loss by the number of positive examples
    if num_positive_examples > 0:
        total_loss = total_loss / num_positive_examples
        total_conf_loss = total_conf_loss / num_positive_examples
        total_coord_loss = total_coord_loss / num_positive_examples
        total_radius_loss = total_radius_loss / num_positive_examples
    
    return total_loss, total_conf_loss, total_coord_loss, total_radius_loss

    



add = r'D:\Bleeding_experiment_ObjDet\tmp\training_for_test1.yml'
with open(add) as fp:
    config = yaml.safe_load(fp)
time_stamp = config['time_stamp']

in_channel_num = config['network']['channel']
voi_size = config['network']['voi_size']
grid_size = config['network']['grid_size']

balance_loss = config['training']['balance_loss']
optimizer_type = config['training']['optimizer_type']
learning_rate = config['training']['learning_rate']
batch_size = config['training']['batch_size']
num_epochs = config['training']['max_epochs']
# patience = config['training']['early_stopping_patience']
augmentation_num = config['training']['augmentation_num']
schedule = config['training']['schedule']
loss_type = config['training']['loss_name'] # centroid_priority, adaptive_loss, hard_mining, other: Default

data_train = np.load(config['data_path']['training_file_name'][0])['data'].astype(np.float32)
for ni in config['data_path']['training_file_name'][1:]:
    data_train = np.concatenate((data_train, np.load(ni)['data'].astype(np.float32)), axis=0)

gt_train = np.load(config['data_path']['training_file_name'][0])['label'].astype(np.float32)
for ni in config['data_path']['training_file_name'][1:]:
    gt_train = np.concatenate((gt_train, np.load(ni)['label'].astype(np.float32)), axis=0)

data_val = np.load(config['data_path']['validation_file_name'])['data'].astype(np.float32)
if in_channel_num==1:
    data_val = data_val[:,np.newaxis,...]
gt_val = np.load(config['data_path']['validation_file_name'])['label'].astype(np.uint8)
gt_val = gt_val[:,np.newaxis,...]
print(data_train.shape)
print(gt_train.shape)
print(data_val.shape)
print(gt_val.shape)

root_output = join(config['data_path']['out_path'],time_stamp)
if not os.path.exists(root_output):
    # Create the folder
    os.makedirs(root_output)
    print(f"Folder created: {root_output}")
else:
    print(f"Folder already exists: {root_output}")

num_scales = len(grid_size)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
lr=learning_rate

# model name : -> anedet, anedet_transform
model = Model_anedet(in_channel_num).to(device)


# Define optimizer: Adam is a popular choice for deep learning tasks
# optimizer = optim.Adam(model.parameters(), lr=0.001)
# if optimizer_type == 'SGD':
#     optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# Scheduler to decrease learning rate every 10 epochs by a factor of 0.1

# Define the learning rate scheduler
if schedule:
    def lr_lambda(epoch):
        if epoch < 50: #50
            return 1.0  # Keep the learning rate as is (0.01)
        elif epoch < 75: #75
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
    # data_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['data'].astype(np.float32)
    # data_tmp = data_tmp[:,np.newaxis,...]
    # gt_tmp = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['label'].astype(np.uint8)
    # gt_tmp = gt_tmp[:,np.newaxis,...]

    augmented_data, augmented_label = data_augmentation.get_data(data_train,
                                gt_train,
                                voi_size = voi_size,
                                augmentation_num = 1,
                                shift_max = 32,
                                do_zoom=False,
                                do_rotation90=True,
                                shuffle=True)
    augmented_data = augmented_data.astype(np.float32)
    
    training_dataset = Custom3DDatasetFromNumpy_multiscale(augmented_data, augmented_label, grid_size=grid_size)
    
    data, label_positions, label_classifications = training_dataset[0]
    # vv = np.array(label_classifications[0])
    # np.where(vv>0)
    # yy = np.array(label_positions[0][6,4,7,:])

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
        c = label_classifications[0].sum().float()
        if c==0:
            print('ooohhhh enolll')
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
        
        total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_rd(predictions, targets, num_scales, balance = balance_loss)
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
    if schedule:
        scheduler.step()  # Update learning rate based on epoch number
    
    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # Clear unused memory and free GPU memory
    # torch.cuda.empty_cache()
    del augmented_data, augmented_label
    # gc.collect()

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
    
    # del data_tmp, gt_tmp
    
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
        
        c = label_classifications[0].sum().float()
        if c==0:
            print('eval ooohhhh enolll')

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
        
    # Compute the 
        
        total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_rd(predictions, targets, num_scales, balance = balance_loss)
            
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

    torch.save(model.state_dict(), join(root_output, "last_model.pth"))

    # if epochs_no_improve == 100:
    #     torch.save(model.state_dict(), join(root_output, "100_model.pth"))

    # if epochs_no_improve == patience:
    #     print("Early stopping triggered.")
    #     break  # Exit the training loop

    # del data_tmp, gt_tmp, augmented_data, augmented_label
    # Clear unused memory and free GPU memory
    # torch.cuda.empty_cache()
    del augmented_data, augmented_label