# -*- coding: utf-8 -*-
"""
Created on Wed Jan 22 13:45:47 2025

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
os.chdir(r'D:\Repositories\yoloDet')
import data_augmentation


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


class DetectionHead_D_Anchors(nn.Module):
    def __init__(self, in_channels, out_channels, num_anchors):
        super(DetectionHead_D_Anchors, self).__init__()
        self.num_anchors = num_anchors
        self.pred = nn.Sequential(
            CNNBlock(in_channels, in_channels),
            CNNBlock(in_channels, out_channels)
        )
        self.conv_confidence = nn.Conv3d(out_channels, num_anchors, kernel_size=1, bias=True)
        self.conv_regression = nn.Conv3d(out_channels, num_anchors * 6, kernel_size=1, bias=True)  # 6 params per anchor

    def forward(self, x):
        x = self.pred(x)
        batch_size, _, D, H, W = x.shape
    
        # Confidence scores for each anchor → [B, A, D, H, W] → permute to [B, D, H, W, A, 1]
        confidence = self.conv_confidence(x).view(batch_size, self.num_anchors, D, H, W)
        confidence = confidence.permute(0, 2, 3, 4, 1)  # [B, D, H, W, A]
    
        # Regression output (6 values per anchor) → [B, A*6, D, H, W]
        regression = self.conv_regression(x).view(batch_size, self.num_anchors, 6, D, H, W)
        regression = regression.permute(0, 3, 4, 5, 1, 2)  # [B, D, H, W, A, 6]
    
        # Apply activations
        confidence = torch.sigmoid(confidence)
        regression[..., :3] = torch.sigmoid(regression[..., :3])  # Center (x,y,z) between 0-1
        regression[..., 3:] = torch.exp(regression[..., 3:])      # Size (w,h,d) positive
    
        return confidence, regression



class Model_anedet_Anchors(nn.Module):
    def __init__(self, in_channel_num, num_anchors):
        super(Model_anedet_Anchors, self).__init__()
        self.num_anchors = num_anchors
        self.encoders = nn.ModuleList([
            Encoder(in_channel_num, 64, stride=1),
            Encoder(64, 128, stride=2),
            Encoder(128, 256, stride=2),
            Encoder(256, 512, stride=2)
        ])
        
        self.ScaleDetections = nn.ModuleList([
            DetectionHead_D_Anchors(512, 256, num_anchors)
        ])

    def forward(self, x):
        for encoder in self.encoders:
            x = encoder(x)
        
        confidences, regressions = [], []
        for scale_detection in self.ScaleDetections:
            confidence, regression = scale_detection(x)
            confidences.append(confidence)
            regressions.append(regression)
            
        return confidences, regressions    
    
#================================= 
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

def compute_3d_iou(box1, box2):
    """
    Compute 3D IoU between two bounding boxes.
    
    Args:
        box1, box2: Tuples (z, y, x, depth, height, width).
        
    Returns:
        IoU: Intersection over Union value.
    """
    z1, y1, x1, d1, h1, w1 = box1
    z2, y2, x2, d2, h2, w2 = box2

    zmin = max(z1 - d1 / 2, z2 - d2 / 2)
    zmax = min(z1 + d1 / 2, z2 + d2 / 2)
    ymin = max(y1 - h1 / 2, y2 - h2 / 2)
    ymax = min(y1 + h1 / 2, y2 + h2 / 2)
    xmin = max(x1 - w1 / 2, x2 - w2 / 2)
    xmax = min(x1 + w1 / 2, x2 + w2 / 2)

    inter_vol = max(0, zmax - zmin) * max(0, ymax - ymin) * max(0, xmax - xmin)
    vol1 = d1 * h1 * w1
    vol2 = d2 * h2 * w2
    union_vol = vol1 + vol2 - inter_vol

    return inter_vol / union_vol if union_vol > 0 else 0 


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

class Custom3DDatasetFromNumpy_multiscale_Anchors_V3(Dataset):
    def __init__(self, data_array, mask_list, grid_size=[12], anchors=[(15, 15, 15), (60, 60, 60)], mode = 'default'):
        self.data_array = data_array  # Shape: [N, 94, 94, 94]
        self.mask_list = mask_list    # List of binary masks
        self.grid_size = grid_size
        self.anchors = np.array(anchors)
        self.mode = mode

    def __len__(self):
        return self.data_array.shape[0]

    def __getitem__(self, idx):
        data = self.data_array[idx]  # Shape: [ch, D, H, W]
        mask = self.mask_list[idx][0]  # Shape: [D, H, W]

        # Re-label the mask to have consecutive labels starting from 1
        mask2 = np.zeros_like(mask, dtype=np.uint8)
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels != 0]
        for ci, cc in enumerate(unique_labels):
            mask2[mask == cc] = ci + 1
        mask = mask2.copy()

        norm_anchors = self.anchors / mask.shape[0]  # Normalize by D for now (assumes cube)

        position_gt_tensors = []
        classification_gt_tensors = []

        for grid in self.grid_size:
            if np.sum(mask) == 0:
                position_gt = np.zeros((grid, grid, grid, len(self.anchors), 6))
                classification_gt = np.zeros((grid, grid, grid, len(self.anchors)))
            else:
                real_bbx = extract_real_center_from_mask(mask)
                normalized_bboxes = [normalize_bounding_box_center(bbox, mask.shape) for bbox in real_bbx]

                position_gt = np.zeros((grid, grid, grid, len(self.anchors), 6))
                classification_gt = np.zeros((grid, grid, grid, len(self.anchors)))

                for bbox in normalized_bboxes:
                    center_z, center_y, center_x, depth, height, width = bbox

                    for anchor_idx, (anchor_d, anchor_h, anchor_w) in enumerate(norm_anchors):
                        # Compute grid cell indices
                        grid_cell_z = int(center_z * grid)
                        grid_cell_y = int(center_y * grid)
                        grid_cell_x = int(center_x * grid)

                        # Clamp indices to valid range
                        grid_cell_z = min(grid_cell_z, grid - 1)
                        grid_cell_y = min(grid_cell_y, grid - 1)
                        grid_cell_x = min(grid_cell_x, grid - 1)

                        if self.mode == 'default': #using center offset 
                            # Compute offsets inside the grid cell
                            offset_z = center_z * grid - grid_cell_z
                            offset_y = center_y * grid - grid_cell_y
                            offset_x = center_x * grid - grid_cell_x
                            # Fill position and classification targets
                            position_gt[grid_cell_z, grid_cell_y, grid_cell_x, anchor_idx] = [
                                offset_z, offset_y, offset_x,
                                depth / anchor_d, height / anchor_h, width / anchor_w
                            ]
                        else: 
                            # Calculate offsets relative to the anchor
                            position_gt[grid_cell_z, grid_cell_y, grid_cell_x, anchor_idx] = [
                                center_z, center_y, center_x, 
                                depth / anchor_d, height / anchor_h, width / anchor_w
                            ]

                        classification_gt[grid_cell_z, grid_cell_y, grid_cell_x, anchor_idx] = 1

            data_tensor = torch.tensor(data, dtype=torch.float32)
            position_gt_tensors.append(torch.tensor(position_gt, dtype=torch.float32))
            classification_gt_tensors.append(torch.tensor(classification_gt, dtype=torch.float32))

        return data_tensor, position_gt_tensors, classification_gt_tensors, norm_anchors
    
import torch.nn as nn

def compute_loss_yolo_multiscale_anchor(predictions, targets, scales, balance=[1.0, 0.5, 0.25]):
    bce_loss = nn.BCELoss()
    mse_loss = nn.MSELoss()

    lambda_coord = 5
    lambda_noobj = 0.5

    total_loss = 0
    total_conf_loss = 0
    total_coord_loss = 0
    total_dims_loss = 0

    for scale_idx in range(scales):
        conf_preds = predictions['conf_preds'][scale_idx]  # [B, G, G, G, A]
        conf_targets = targets['conf_targets'][scale_idx]  # [B, G, G, G, A]

        
        bbox_preds = predictions['bbox_preds'][scale_idx]  # [B, G, G, G, A, 6]
        bbox_targets = targets['bbox_targets'][scale_idx]  # [B, G, G, G, A, 6]

        # Squeeze confidence dimensions to match for loss
        # conf_preds = conf_preds.squeeze(-1)      # [B, G, G, G, A]
        # conf_targets = conf_targets.squeeze(-1)  # [B, G, G, G, A]

        # Create masks
        pos_mask = conf_targets > 0
        neg_mask = conf_targets == 0

        # Count number of positive samples
        num_positive_examples = pos_mask.sum().float()

        # Confidence Loss
        if num_positive_examples > 0:
            conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask])
        else:
            conf_loss_pos = torch.tensor(0.0, device=conf_preds.device)

        conf_loss_neg = lambda_noobj * bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])
        conf_loss = conf_loss_pos + conf_loss_neg

        # Regression Loss
        if num_positive_examples > 0:
            bbox_preds_flat = bbox_preds.reshape(-1, 6)
            bbox_targets_flat = bbox_targets.reshape(-1, 6)
            pos_mask_flat = pos_mask.reshape(-1)

            pred_centers = bbox_preds_flat[pos_mask_flat, :3]
            target_centers = bbox_targets_flat[pos_mask_flat, :3]
            pred_dims = bbox_preds_flat[pos_mask_flat, 3:]
            target_dims = bbox_targets_flat[pos_mask_flat, 3:]

            loss_coord = lambda_coord * mse_loss(pred_centers, target_centers)
            loss_dims = lambda_coord * mse_loss(torch.sqrt(pred_dims + 1e-6), torch.sqrt(target_dims + 1e-6)) #+ 1e-6 is added inside sqrt() to prevent NaNs if dimensions are zero
            reg_loss = loss_coord + loss_dims
        else:
            reg_loss = torch.tensor(0.0, device=conf_preds.device)
            loss_coord = torch.tensor(0.0, device=conf_preds.device)
            loss_dims = torch.tensor(0.0, device=conf_preds.device)

        # Weighted total scale loss
        scale_weight = balance[scale_idx]
        scale_loss = scale_weight * (conf_loss + reg_loss)

        total_loss += scale_loss
        total_conf_loss += scale_weight * conf_loss
        total_coord_loss += scale_weight * loss_coord
        total_dims_loss += scale_weight * loss_dims

    if num_positive_examples > 0:
        total_loss /= num_positive_examples
        total_conf_loss /= num_positive_examples
        total_coord_loss /= num_positive_examples
        total_dims_loss /= num_positive_examples

    return total_loss, total_conf_loss, total_coord_loss, total_dims_loss

import yaml
import argparse
add = r'D:\Bleeding_experiment_ObjDet\tmp\training_for_test1.yml'
with open(add) as fp:
    config = yaml.safe_load(fp)
time_stamp = config['time_stamp']

in_channel_num = config['network']['channel']
model_name = config['network']['model_name']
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
# loss_type = config['training']['loss_name'] # centroid_priority, adaptive_loss, hard_mining, other: Default
loss_type = 'Default'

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
anchors= np.array([(15, 15, 15), (60, 60, 60)]) #-->please review "Custom3DDatasetFromNumpy_multiscale_Anchors", we use "normalize_bounding_box_center'

# model name : -> anedet, anedet_transform
model = Model_anedet_Anchors(in_channel_num, num_anchors = len(anchors)).to(device)

torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # Clipping gradients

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

    augmented_data, augmented_label = data_augmentation.get_data(data_train,
                                gt_train,
                                voi_size = voi_size,
                                augmentation_num = 3,
                                shift_max = 16,
                                do_zoom=False,
                                do_rotation90=True,
                                shuffle=True)
    augmented_data = augmented_data.astype(np.float16)
    augmented_label = augmented_label.astype(np.float16)
    
    training_dataset = Custom3DDatasetFromNumpy_multiscale_Anchors_V3(augmented_data, augmented_label, grid_size=grid_size ,anchors=anchors)
    # training_dataset = Custom3DDatasetFromNumpy_multiscale_Anchors(augmented_data, augmented_label, grid_size=grid_size ,anchors=anchors)
    
    data, label_positions, label_classifications, norm_anchors = training_dataset[0]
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
    
    for batch_idx, (data, label_positions, label_classifications, norm_ancors) in enumerate(training_loader):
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
        total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_anchor(predictions, targets, num_scales, balance = balance_loss)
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
    augmented_data = augmented_data.astype(np.float16)
    augmented_label = augmented_label.astype(np.float16)
    
    # del data_tmp, gt_tmp
    
    validation_dataset = Custom3DDatasetFromNumpy_multiscale_Anchors_V3(augmented_data, augmented_label, grid_size=grid_size, anchors= anchors)
    # validation_dataset = Custom3DDatasetFromNumpy_multiscale_Anchors(augmented_data, augmented_label, grid_size=grid_size, anchors= anchors)
    
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False)
    
    # Initialize accumulators
    total_loss_epoch = 0.0
    conf_loss_epoch = 0.0
    coord_loss_epoch = 0.0
    dims_loss_epoch = 0.0
    num_batches_val = len(validation_dataset)
    model.eval()
    
    for batch_idx, (data, label_positions, label_classifications, norm_ancors) in enumerate(validation_loader):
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
        
        total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_anchor(predictions, targets, num_scales, balance = balance_loss)
            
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
 
    
    

