# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 14:21:51 2025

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
from f_loss_DETR import compute_loss_mednet_query # (pred_confidence, pred_regression, targets, lambda_coord=5.0):
from f_model_mednet import Model_MedNet_Query

import data_augmentation
import torch.nn.functional as F
import pandas as pd
  
def record_loss(loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, file_path="training_losses.xlsx"):
    # Prepare the loss data for the current epoch
    loss_data = {
        'Epoch': epoch,
        'Total Loss': avg_total_loss,
        'Confidence Loss': avg_conf_loss,
        'Center Loss': avg_loss_coord,
        'Dim Loss': avg_loss_dims
    }
    
    # Append the current epoch's loss data to the records
    loss_records.append(loss_data)
    
    # Convert the list of records to a DataFrame
    df = pd.DataFrame(loss_records)
    
    # Write the DataFrame to an Excel file (overwrite the file each time)
    df.to_excel(file_path, index=False)
    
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

def custom_collate(batch):
    data = torch.stack([x[0] for x in batch])
    targets = [x[1] for x in batch]
    return data, targets
class Custom3DDatasetFromNumpy_multiscale(Dataset):
    def __init__(self, data_array, mask_list, num_classes=1):
        self.data_array = data_array  # [N, C, D, H, W]
        self.mask_list = mask_list    # list of 3D masks (binary or labeled)
        self.num_classes = num_classes

    def __len__(self):
        return self.data_array.shape[0]

    def __getitem__(self, idx):
        data = self.data_array[idx]             # [C, D, H, W]
        mask = self.mask_list[idx][0]           # [D, H, W]

        # Relabel mask to ensure distinct connected components
        mask2 = np.zeros_like(mask, dtype=np.uint8)
        unique_labels = np.unique(mask)
        unique_labels = unique_labels[unique_labels != 0]
        for ci, cc in enumerate(unique_labels):
            mask2[mask == cc] = ci + 1
        mask = mask2.copy()

        # Extract and normalize bounding boxes
        if np.sum(mask) == 0:
            normalized_bboxes = []
        else:
            real_bbx = extract_real_center_from_mask(mask)  # returns (cz, cy, cx, dz, dy, dx)
            normalized_bboxes = [normalize_bounding_box_center(bbox, mask.shape) for bbox in real_bbx]

        # Convert data to float32 tensor
        data_tensor = torch.tensor(data, dtype=torch.float32)

        # Build target dictionary
        if len(normalized_bboxes) > 0:
            boxes_tensor = torch.tensor(normalized_bboxes, dtype=torch.float32)  # shape: [N, 6]
            
            # One-hot encode labels
            labels_tensor = torch.zeros((len(normalized_bboxes), self.num_classes), dtype=torch.float32)
            labels_tensor[:, 0] = 1.0  # Class 0 is foreground class (you can adjust if needed)
        else:
            boxes_tensor = torch.zeros((0, 6), dtype=torch.float32)
            labels_tensor = torch.zeros((0, self.num_classes), dtype=torch.float32)

        target = {
            "boxes": boxes_tensor,    # [N, 6]
            "labels": labels_tensor   # [N, num_classes]
        }

        return data_tensor, target

def check_confidence_uniformity(confidences, threshold_std=0.01, threshold_range=0.02):
    """
    Checks if the confidence values are too uniform.
    
    Args:
        confidences (Tensor): shape [B, num_queries, 1] or [B, num_queries]
        threshold_std (float): standard deviation threshold to trigger a warning
        threshold_range (float): (max - min) threshold to trigger a warning
    """
    if confidences.ndim == 3:
        confidences = confidences.squeeze(-1)  # [B, Q]

    for i, conf in enumerate(confidences):  # Loop over batch
        std = conf.std().item()
        min_val = conf.min().item()
        max_val = conf.max().item()
        conf_range = max_val - min_val

        if std < threshold_std or conf_range < threshold_range:
            print(f"⚠️  Warning: Uniform confidence detected in sample {i}")
            print(f"   → Std: {std:.6f}, Range: {conf_range:.6f}")
            print(f"   → Confidences: {conf.cpu().detach().numpy()}")

in_channel_num = 1
voi_size = 96

learning_rate = 0.0001
lambda_coord = 2 # 5
lambda_noobj = 1 #0.5

batch_size = 4
num_epochs = 100
augmentation_num = 4
schedule = True
resnet = True
# root_npz = '/home/rizki/npz_data/lung_cad_npz_data'
# root_output ='/home/rizki/bleeding_data_alanysis/RTDETR/Lung3-res'
root_npz = 'D:\\Lung_data\\lung_cad_npz_data\\'
root_output ='D:\\RTDETR\\nodule_experiment'

data_train = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['data'].astype(np.float32)
data_train = data_train[:,np.newaxis,...]
gt_train = np.load(join(root_npz, 'training_data_for_3d_unet_483_w128_aug0.npz'))['label'].astype(np.uint8)
gt_train = gt_train[:,np.newaxis,...]

data_val = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w96_aug4.npz'))['data'].astype(np.float32)
data_val = data_val[:,np.newaxis,...]
gt_val = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w96_aug4.npz'))['label'].astype(np.uint8)
gt_val = gt_val[:,np.newaxis,...]

print(data_train.shape)
print(gt_train.shape)
print(data_val.shape)
print(gt_val.shape)   


if not os.path.exists(root_output):
    # Create the folder
    os.makedirs(root_output)
    print(f"Folder created: {root_output}")
else:
    print(f"Folder already exists: {root_output}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = Model_MedNet_Query(in_channel_num).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
#==== LOss 

# Define the learning rate scheduler
if schedule:
        # Parameters
    base_lr = learning_rate
    min_lr = 0.00001
    warmup_epochs = 10

    import math
    def cosine_with_warmup_and_min_lr(epoch):
        if epoch < warmup_epochs:
            # Linear warmup from min_lr to base_lr
            return (epoch / warmup_epochs) * ((base_lr - min_lr) / base_lr) + (min_lr / base_lr)
        else:
            cosine_decay = 0.5 * (1 + math.cos(math.pi * (epoch - warmup_epochs) / (num_epochs - warmup_epochs)))
            return (min_lr + (base_lr - min_lr) * cosine_decay) / base_lr
    # Scheduler that uses the above lambda function
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=cosine_with_warmup_and_min_lr)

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
    
    training_dataset = Custom3DDatasetFromNumpy_multiscale(augmented_data, augmented_label, num_classes=1, )
    # data, target = training_dataset[0]
    training_loader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True, collate_fn=custom_collate)
    
    
    # training

    # Initialize accumulators 
    total_loss_epoch = 0.0
    conf_loss_epoch = 0.0
    coord_loss_epoch = 0.0
    dims_loss_epoch = 0.0
    num_batches = len(training_loader)
    model.train()
    for batch_idx, (data, targets) in enumerate(training_loader):
        data = data.to(device)
        # for b in range(len(targets)):
        #     if torch.isnan(targets[b]['boxes']).any() or torch.isinf(targets[b]['boxes']).any():
        #         print(f"⚠️ NaN or Inf in target boxes at batch {b}")
        #     if torch.isnan(targets[b]['labels']).any() or torch.isinf(targets[b]['labels']).any():
        #         print(f"⚠️ NaN or Inf in target labels at batch {b}")   
        output_classifications, output_positions = model(data)

        # print("🧪 pred_logits stats:", output_classifications.min().item(), output_classifications.max().item())
        if not torch.isfinite(output_classifications[0]).all():
            print("⚠️ Warning: NaN or Inf detected in model output - output_classifications!")
        # decoded = torch.nan_to_num(decoded, nan=0.0, posinf=10.0, neginf=0.0)

        outputs = {
                    "pred_logits": output_classifications[0].cpu(),  # (B, Q, 1or num_class)
                    "pred_boxes": output_positions[0].cpu()    # (B, Q, 6)
                }
        if output_classifications[0].min().item() < 0 or output_classifications[0].max().item()>1:
            print("pred_probs range:", output_classifications[0].min().item(), output_classifications[0].max().item())
        for ii in targets:
            ii = ii['labels']
            if ii.min().item() < 0 or ii.max().item()>1:
                print("target_probs range:", ii.min().item(), ii.max().item())
        
        # calculating loss
        total_loss, conf_loss, coord_loss, dims_loss = compute_loss_mednet_query(
            output_classifications[0].cpu(), output_positions[0].cpu(), targets, lambda_coord=1
        )

        # Backpropagation
        total_loss.backward() 
        optimizer.step()  # Update model parameters
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
    
        # Accumulate losses
        total_loss_epoch += total_loss.item()
        conf_loss_epoch += conf_loss.item()
        coord_loss_epoch += coord_loss.item()
        dims_loss_epoch += dims_loss.item()
    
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
    validation_dataset = Custom3DDatasetFromNumpy_multiscale(augmented_data, augmented_label, num_classes=1)
    # data, target = validation_dataset[0]
    validation_loader = DataLoader(validation_dataset, batch_size=1, shuffle=False, collate_fn=custom_collate)
    
    # Initialize accumulators
    total_loss_epoch = 0.0
    conf_loss_epoch = 0.0
    coord_loss_epoch = 0.0
    dims_loss_epoch = 0.0
    num_batches_val = len(validation_dataset)
    
    model.eval()
    for batch_idx, (data, targets) in enumerate(validation_loader):
        with torch.no_grad():  # Disable gradient calculation for validation
            data = data.to(device)
           
        output_classifications, output_positions = model(data)
        if epoch>5:
            check_confidence_uniformity(output_classifications)
        outputs = {
                    "pred_logits": output_classifications[0].cpu(),  # (B, Q, 1)
                    "pred_boxes": output_positions[0].cpu()    # (B, Q, 6)
                }
        
        # calculating loss
        total_loss, conf_loss, coord_loss, dims_loss = compute_loss_mednet_query(
            output_classifications[0].cpu(), output_positions[0].cpu(), targets, lambda_coord=1
        )
        
        # Accumulate losses
        total_loss_epoch += total_loss.item()
        conf_loss_epoch += conf_loss.item()
        coord_loss_epoch += coord_loss.item()
        dims_loss_epoch += dims_loss.item()
    
    # Compute average losses for the epoch
    avg_total_loss = total_loss_epoch / num_batches
    avg_conf_loss = conf_loss_epoch / num_batches
    avg_loss_coord = coord_loss_epoch / num_batches
    avg_loss_dims = dims_loss_epoch / num_batches
    # Optionally, print or save the losses
    print(f" Validation => - Avg Total Loss: {avg_total_loss:.4f}, ")
    
    # Optionally, record to a file
    record_loss(val_loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, 
                file_path=join(root_output, "val_losses.xlsx"))

    # Early stopping check
    if avg_total_loss < best_val_loss:
        best_val_loss = avg_total_loss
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
 
    
    

