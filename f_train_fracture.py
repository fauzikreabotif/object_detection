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
import torch.nn.functional as F
import pandas as pd
import random
import yaml
import argparse

# os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import convert_center_to_corners, normalize_bounding_box_center, center_create_3d_grid_gt_separate
from f_models_dev import Model_anedet
from f_loss import compute_loss_yolo_multiscale, record_loss

def extract_voi_center_crop_and_update_boxes(volume, boxes, crop_size=(96, 96, 96)):
    """
    Extracts a center-cropped VOI and updates boxes:
      - keeps only boxes whose centers are inside the crop,
      - recalculates box centers relative to cropped volume,
      - clips box size if it extends beyond cropped volume boundary.

    Parameters:
        volume (ndarray): 3D array (D, H, W)
        boxes (ndarray): Array of shape (N, 6): [cx, cy, cz, dx, dy, dz]
        crop_size (tuple): (crop_d, crop_h, crop_w)

    Returns:
        cropped_volume (ndarray): Cropped 3D volume
        new_boxes (ndarray): Updated boxes relative to cropped volume
    """
    D, H, W = volume.shape
    crop_d, crop_h, crop_w = crop_size

    # Calculate cropping indices (centered)
    start_z = max(0, D // 2 - crop_d // 2)
    start_y = max(0, H // 2 - crop_h // 2)
    start_x = max(0, W // 2 - crop_w // 2)

    end_z = start_z + crop_d
    end_y = start_y + crop_h
    end_x = start_x + crop_w

    # Crop the volume
    cropped_volume = volume[start_z:end_z, start_y:end_y, start_x:end_x]

    new_boxes = []
    for box in boxes:
        cx, cy, cz, dx, dy, dz = box

        # Check if center is inside the crop
        if (start_x <= cx < end_x) and (start_y <= cy < end_y) and (start_z <= cz < end_z):
            # Adjust center
            new_cx = cx - start_x
            new_cy = cy - start_y
            new_cz = cz - start_z

            # Calculate min/max box corners
            xmin = new_cx - dx / 2
            xmax = new_cx + dx / 2
            ymin = new_cy - dy / 2
            ymax = new_cy + dy / 2
            zmin = new_cz - dz / 2
            zmax = new_cz + dz / 2

            # Clip to VOI boundary
            xmin = np.clip(xmin, 0, crop_w)
            xmax = np.clip(xmax, 0, crop_w)
            ymin = np.clip(ymin, 0, crop_h)
            ymax = np.clip(ymax, 0, crop_h)
            zmin = np.clip(zmin, 0, crop_d)
            zmax = np.clip(zmax, 0, crop_d)

            # Recompute center and size
            clipped_cx = (xmin + xmax) / 2
            clipped_cy = (ymin + ymax) / 2
            clipped_cz = (zmin + zmax) / 2
            clipped_dx = xmax - xmin
            clipped_dy = ymax - ymin
            clipped_dz = zmax - zmin

            new_boxes.append([clipped_cx, clipped_cy, clipped_cz, clipped_dx, clipped_dy, clipped_dz])

    return cropped_volume, np.array(new_boxes)

  
from scipy.ndimage import shift as ndi_shift

def _rotate_90(coord1, coord2, size1, size2, k):
    """Rotate a 2D point (coord1, coord2) 90° counter-clockwise `k` times in a plane of shape (size1, size2)."""
    for _ in range(k):
        coord1, coord2 = coord2, size1 - 1 - coord1
        size1, size2 = size2, size1  # update after each rotation
    return coord1, coord2

def augment_vois_numpy(vois, boxes, n_augment=1, shift=5, rotate=True, shuffle=True):
    # vois = all_vois.copy();  boxes = all_boxes
    """
    Apply random shift and rotation to each VOI and its corresponding boxes.
    
    Parameters:
        vois: list of np.ndarray (3D arrays)
        boxes: list of list of boxes [ [cz, cy, cx, dz, dy, dx], ... ]
        n_augment: number of augmentations per VOI
        shift: maximum random shift
        rotate: apply 90-degree rotation
        shuffle: shuffle the final result

    Returns:
        aug_vois: list of augmented 3D volumes (same shape as input)
        aug_boxes: list of corresponding updated boxes
    """
    aug_vois = []
    aug_boxes = []

    for voi, box_list in zip(vois, boxes):
        #voi =vois[0];  box_list = boxes[0]
        D, H, W = voi.shape

        for _ in range(n_augment):
            new_voi = np.copy(voi)
            
            shifted_boxes = []

            # ----------------------- SHIFT -----------------------
            if shift > 0:
                dz = np.random.randint(-shift, shift + 1)
                dy = np.random.randint(-shift, shift + 1)
                dx = np.random.randint(-shift, shift + 1)
                
                # Shift the image
                new_voi = ndi_shift(new_voi, shift=(dz, dy, dx), mode='constant', cval=0)
                
                # Shift the boxes
                for box in box_list:
                    cz, cy, cx, dz_, dy_, dx_ = box
                    new_cx = np.clip(cx + dx, 0, W - 1)
                    new_cy = np.clip(cy + dy, 0, H - 1)
                    new_cz = np.clip(cz + dz, 0, D - 1)
                    shifted_boxes.append([new_cz, new_cy, new_cx, dz_, dy_, dx_])
            else:
                shifted_boxes = [b.copy() for b in box_list]


            # # --------------------- check  ----------------------
            # bi = np.array([convert_center_to_corners(bi) for bi in shifted_boxes]).astype(np.uint16)
            # visualize_gt(new_voi, bi, 58)
            
            # --------------------- ROTATION ---------------------
            if rotate:
                # Define axis orders for rotation
                axis_order = [(1, 2), (0, 2), (0, 1)]  # (z, y, x)
                
                # Randomly select axis and rotation angle
                k = random.randint(1, 3)  # number of 90° rotations
                a = random.randint(0, 2)  # select axis plane to rotate in
                axes = axis_order[a]      # get corresponding axes
                
                # Rotate image
                new_voi = np.rot90(new_voi, k=k, axes=axes)
                
                # Update shape after rotation
                D, H, W = new_voi.shape

                # Rotate boxes
                for i in range(len(shifted_boxes)):
                    cz, cy, cx, dz_, dy_, dx_ = shifted_boxes[i]

                    if axes == (1, 2):  # rotate in (y, x) plane, around z-axis
                        cx, cy = _rotate_90(cx, cy, W, H, k)
                        if k % 2 == 1:
                            dx_, dy_ = dy_, dx_

                    elif axes == (0, 2):  # rotate in (z, x) plane, around y-axis
                        cx, cz = _rotate_90(cx, cz, W, D, k)
                        if k % 2 == 1:
                            dx_, dz_ = dz_, dx_

                    elif axes == (0, 1):  # rotate in (z, y) plane, around x-axis
                        cy, cz = _rotate_90(cy, cz, H, D, k)
                        if k % 2 == 1:
                            dy_, dz_ = dz_, dy_

                    shifted_boxes[i] = [cz, cy, cx, dz_, dy_, dx_]
                        
            # --------------------- check  ----------------------        
            # bi = np.array([convert_center_to_corners(bi) for bi in [[58.0, 69.0, 39.0, 26.0, 6.0, 23.0]]]).astype(np.uint16)
            # visualize_gt(new_voi, bi, 58)
                
            aug_vois.append(new_voi)
            aug_boxes.append(shifted_boxes)
        
        
        # --------------------- check  ---------------------- 
        # for av, ab in zip(aug_vois, aug_boxes):
        #     islice = ab[0][0]
        #     bi = np.array([convert_center_to_corners(bi) for bi in ab]).astype(np.uint16)
        #     visualize_gt(av, bi, int(islice))
        

    if shuffle:
        combined = list(zip(aug_vois, aug_boxes))
        random.shuffle(combined)
        aug_vois, aug_boxes = zip(*combined)
        aug_vois, aug_boxes = list(aug_vois), list(aug_boxes)

    return aug_vois, aug_boxes


class Custom3DDatasetFromVOI(Dataset):
    def __init__(self, vois, adjusted_boxes_list, num_classes=1, voi_size = 96, grid_size = [12]):
        """
        Args:
            vois (ndarray): shape [N, D, H, W] or [N, 128, 128, 128]
            adjusted_boxes_list (list): list of arrays, each [num_boxes, 6] in (cz, cy, cx, dz, dy, dx)
            num_classes (int): Number of foreground classes (default 1)
        """
        self.vois = vois
        self.adjusted_boxes = adjusted_boxes_list
        self.num_classes = num_classes
        self.s = voi_size
        self.grid_size = grid_size
    def __len__(self):
        return len(self.vois)

    def __getitem__(self, idx):
        data = self.vois[idx]  # shape: [D, H, W]
        boxes = self.adjusted_boxes[idx]  # shape: [N, 6] or empty
        
        # Generate position and classification ground truth from the mask
        position_gt_tensors = []; classification_gt_tensors = []
        for i_sc in range(len(self.grid_size)):
            if boxes.shape[0] > 0:
                normalized_bboxes = [normalize_bounding_box_center(bi, (self.s,self.s,self.s))  for bi in boxes]
                position_gt, classification_gt = center_create_3d_grid_gt_separate(normalized_bboxes, grid_size=self.grid_size[i_sc])
    
                # You can add per-box class labels here if needed
                labels_tensor = torch.zeros((len(boxes), self.num_classes), dtype=torch.float32)
                labels_tensor[:, 0] = 1.0  # One-hot for foreground class
            else:
                position_gt = torch.zeros((0, 6), dtype=torch.float32)
                labels_tensor = torch.zeros((0, self.num_classes), dtype=torch.float32)
    
             # Convert to torch tensors
            position_gt_tensors.append(torch.tensor(position_gt, dtype=torch.float32))  # Position ground truth
            classification_gt_tensors.append(torch.tensor(classification_gt, dtype=torch.float32))  # Classification ground truth
        
        data_tensor = torch.tensor(data.copy(), dtype=torch.float32).unsqueeze(0)  # [C=1, D, H, W] #add channel
        return data_tensor, position_gt_tensors, classification_gt_tensors



def training_from_yml(args):
    with open(args.training_config_file) as fp:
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
    loss_type = config['training']['loss_name'] # centroid_priority, adaptive_loss, hard_mining, other: Default

    data_train = np.load(config['data_path']['training_file_name'][0])["vois"].astype(np.float32)
    for ni in config['data_path']['training_file_name'][1:]:
        data_train = np.concatenate((data_train, np.load(ni)["vois"].astype(np.float32)), axis=0)
    # if in_channel_num == 1:
    #     data_train = data_train[:, np.newaxis, ...]

    gt_train = list(np.load(config['data_path']['training_file_name'][0], allow_pickle=True)["boxes"])
    for ni in config['data_path']['training_file_name'][1:]:
        gt_train = gt_train + list(np.load(ni, allow_pickle=True)["boxes"])

    data_val = np.load(config['data_path']['validation_file_name'])["vois"].astype(np.float32)
    # if in_channel_num == 1:
    #     data_val = data_val[:, np.newaxis, ...]

    gt_val = list(np.load(config['data_path']['validation_file_name'], allow_pickle=True)["boxes"])

    print(data_train.shape)
    print(len(gt_train))
    print(data_val.shape)
    print(len(gt_val))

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
    if model_name == "anedet":
        model = Model_anedet(in_channel_num).to(device)
    # elif model_name == "anedet_transform":
    #     model = Model_T(in_channel_num).to(device)

    # Define optimizer: Adam is a popular choice for deep learning tasks
    # optimizer = optim.Adam(model.parameters(), lr=0.001)
    if optimizer_type == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005)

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
        
        augmented_data, augmented_label  = augment_vois_numpy(data_train, gt_train, n_augment=augmentation_num, shift=16, rotate=True, shuffle=True)
        adj_augmented_data = []; adj_augmented_label = []
        for av, ab in zip(augmented_data, augmented_label):
            av, ab = extract_voi_center_crop_and_update_boxes(av, ab, crop_size=(96, 96, 96))
            adj_augmented_data.append(av); adj_augmented_label.append(ab)

        training_dataset = Custom3DDatasetFromVOI(adj_augmented_data, adj_augmented_label, num_classes=1, voi_size = voi_size, grid_size=grid_size)
        # data, label_positions, label_classifications = training_dataset[5]
        training_loader = DataLoader(training_dataset, batch_size=batch_size)
    
        # training

        # Initialize accumulators 
        total_loss_epoch = 0.0
        conf_loss_epoch = 0.0
        coord_loss_epoch = 0.0
        dims_loss_epoch = 0.0
        num_batches = len(training_loader)
        model.train()
            
        for batch_idx, (data, label_positions, label_classifications) in enumerate(training_loader):
            # torch.autograd.set_detect_anomaly(True)

            data = data.to(device)  # Send input data to device
            label_positions = [i.to(device) for i in label_positions]  # i = scales, Send position labels to device [batch, 12, 12, 12, poss]
            label_classifications = [i.to(device) for i in label_classifications]  # i = scales,  Send classification labels to device
            c = label_classifications[0].sum().float()
            if c==0:
                print('ooohhhh enolll')
            optimizer.zero_grad()  # Clear previous gradients
            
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
            
            total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale(predictions, targets, num_scales, balance = balance_loss)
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
        
        validation_dataset = Custom3DDatasetFromVOI(data_val, gt_val, num_classes=1, voi_size = voi_size, grid_size=grid_size)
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
     
            total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale(predictions, targets, num_scales, balance = balance_loss)
                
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


def main():

    parser = argparse.ArgumentParser(    
                description='Training of 3D OD model',
                add_help=True)
    subparsers = parser.add_subparsers()

    parser_conf = subparsers.add_parser("yml", help="Set configurations via yml file")
    parser_conf.add_argument("training_config_file", help='path of training config file (.yml)')
    parser_conf.set_defaults(handler=training_from_yml)
    args = parser.parse_args()
    if hasattr(args, 'handler'):
        args.handler(args)
    else:
        parser.print_help()
if __name__ == '__main__':
    main()


    
 



