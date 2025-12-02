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
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import data_augmentation
import yaml
import argparse

from only4revisi_f_models_dev import Model_anedet
# from f_models import Model_anedet
from f_model_mednet import Model_mednet
from f_backboneresnet import resnet_pretrained, resnet_unet, ResNet18_scratch, ResNet18_T_scratch
from f_utilities import extract_real_center_from_mask, normalize_bounding_box_center, center_create_3d_grid_gt_separate
from f_loss import record_loss, compute_loss_yolo_multiscale, compute_loss_yolo_multiscale_adaptive, compute_loss_yolo_multiscale_hard_mining, compute_loss_centroid_priority, compute_loss_with_uncertainty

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
                print(np.max(mask))
                # For negative samples, we set the ground truth tensors accordingly:
                position_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 6))  # All zeros for position
                classification_gt = np.zeros((self.grid_size[i_sc], self.grid_size[i_sc], self.grid_size[i_sc], 1))  # All zeros for classification
            else:
                # For positive samples (with objects):
                real_bbx,_ = extract_real_center_from_mask(mask)  # Extract bounding boxes
                # print(real_bbx)
                normalized_bboxes = [normalize_bounding_box_center(bbox, mask.shape) for bbox in real_bbx]  # Normalize bboxes
                position_gt, classification_gt = center_create_3d_grid_gt_separate(normalized_bboxes, grid_size=self.grid_size[i_sc])  # Create ground truth
                if np.max(classification_gt)==0:
                    print('-_- i founded!')
            # Convert to torch tensors
            data_tensor = torch.tensor(data, dtype=torch.float32)  # Input data
            position_gt_tensors.append(torch.tensor(position_gt, dtype=torch.float32))  # Position ground truth
            classification_gt_tensors.append(torch.tensor(classification_gt, dtype=torch.float32))  # Classification ground truth
        
        return data_tensor, position_gt_tensors, classification_gt_tensors

def training_from_yml(args):
    with open(args.training_config_file) as fp:
        config = yaml.safe_load(fp)
    time_stamp = config['time_stamp']

    in_channel_num = config['network']['channel']
    model_name = config['network']['model_name']
    voi_size = config['network']['voi_size']
    grid_size = config['network']['grid_size']
    activation = config['network'].get('activation', False)

    aspp = config['network'].get('aspp', False) if 'network' in config else False
    swin = config['network'].get('swin', False) if 'network' in config else False
    uncertain = config['network'].get('uncertain', False) if 'network' in config else False



    balance_loss = config['training']['balance_loss']
    optimizer_type = config['training']['optimizer_type']
    learning_rate = config['training']['learning_rate']
    batch_size = config['training']['batch_size']
    num_epochs = config['training']['max_epochs']
    # patience = config['training']['early_stopping_patience']
    augmentation_num = config['training']['augmentation_num']
    aug_zoom = config['training'].get('aug_zoom', False)
    schedule = config['training']['schedule']
    loss_type = config['training']['loss_name'] # centroid_priority, adaptive_loss, hard_mining, other: Default

    data_train = np.load(config['data_path']['training_file_name'][0])['data'].astype(np.float32)
    for ni in config['data_path']['training_file_name'][1:]:
        data_train = np.concatenate((data_train, np.load(ni)['data'].astype(np.float32)), axis=0)
    # data_train = data_train[:,np.newaxis,...]#--> only for lung

    gt_train = np.load(config['data_path']['training_file_name'][0])['label'].astype(np.float32)
    for ni in config['data_path']['training_file_name'][1:]:
        gt_train = np.concatenate((gt_train, np.load(ni)['label'].astype(np.float32)), axis=0)
    # gt_train = gt_train[:,np.newaxis,...]#--> only for lung


    data_val = np.load(config['data_path']['validation_file_name'])['data'].astype(np.float32)
    if len(data_train.shape)>len(data_val.shape):
        data_val = data_val[:,np.newaxis,...]
    gt_val = np.load(config['data_path']['validation_file_name'])['label'].astype(np.uint8)
    if len(gt_train.shape)>len(gt_val.shape):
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
    if model_name == "anedet_revisi64":
        model = Model_anedet(in_channel_num, activation = activation, aspp = aspp, swinlite = swin).to(device)
        # model = Model_anedet(in_channel_num, activation = activation, aggregation = True).to(device)
    elif model_name == "anedet_mhsa":
        model = Model_T(in_channel_num).to(device)
    elif model_name == "anedet_RT":
        print(model_name)
        model = annedet_RTTR3D(in_channel_num, resnet=False).to(device)
    elif model_name == "meddet":
        model = Model_mednet(in_channel_num, activation='exp').to(device)
    # elif model_name == "resnetdet":
    #     model = resnet_scratch(in_channel_num).to(device) 
    # elif model_name == "resnet_pretrained":
    #     model = resnet_pretrained(in_channel_num).to(device) 
    elif model_name == "resnet_unet":
        model = resnet_unet(in_channel_num).to(device)
    elif model_name == "ResNet18_scratch":
        model = ResNet18_scratch(in_channel_num).to(device)    
    elif model_name == "ResNet18_T_scratch":
        model = ResNet18_T_scratch(in_channel_num).to(device)  

    # Define optimizer: Adam is a popular choice for deep learning tasks
    # optimizer = optim.Adam(model.parameters(), lr=0.001)
    if optimizer_type == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005)
    elif optimizer_type == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)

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
                                    augmentation_num = augmentation_num,
                                    shift_max = 16,
                                    do_zoom=aug_zoom,
                                    do_rotation90=True,
                                    shuffle=True)
        augmented_data = augmented_data.astype(np.float32)

        # del data_tmp, gt_tmp
        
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
            # torch.autograd.set_detect_anomaly(True)

            data = data.to(device)  # Send input data to device
            label_positions = [i.to(device) for i in label_positions]  # i = scales, Send position labels to device [batch, 12, 12, 12, poss]
            label_classifications = [i.to(device) for i in label_classifications]  # i = scales,  Send classification labels to device
            c = label_classifications[0].sum().float()
            if c==0:
                print('ooohhhh enolll')
            optimizer.zero_grad()  # Clear previous gradients
            # Forward pass through the model
            if uncertain:
                output_classifications, output_positions, logvars = model(data)
                # Convert outputs and targets to the correct format
                predictions = {
                    'conf_preds': output_classifications,  # Adjust based on your output format
                    'bbox_preds': output_positions,  # Adjust based on your output format
                    'logvar_preds' : logvars
                }
            else: 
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
            if loss_type == 'hard_mining':
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_hard_mining(predictions, targets, num_scales, balance = balance_loss)
            elif loss_type == 'adaptive_loss':
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_adaptive(predictions, targets, num_scales, balance = balance_loss,  device=device)
            elif loss_type == 'centroid_priority':
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_centroid_priority(predictions, targets, num_scales, balance = balance_loss, lambda_center=10, lambda_dim=1, lambda_conf=1, lambda_noobj=0.5)
            elif uncertain:
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_with_uncertainty(predictions, targets, num_scales, balance = balance_loss)
            else: 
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

                # Forward pass through the model
                if uncertain:
                    output_classifications, output_positions, logvars = model(data)
                    # Convert outputs and targets to the correct format
                    predictions = {
                        'conf_preds': output_classifications,  # Adjust based on your output format
                        'bbox_preds': output_positions,  # Adjust based on your output format
                        'logvar_preds' : logvars
                    }
                else: 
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
            if loss_type == 'hard_mining':
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_hard_mining(predictions, targets, num_scales, balance = balance_loss)
            elif loss_type == 'adaptive_loss':
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_yolo_multiscale_adaptive(predictions, targets, num_scales, balance = balance_loss,  device=device)
            elif loss_type == 'centroid_priority':
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_centroid_priority(predictions, targets, num_scales, balance = balance_loss, lambda_center=10, lambda_dim=1, lambda_conf=1, lambda_noobj=0.5)
            elif uncertain:
                total_loss, conf_loss, loss_coord, loss_dims = compute_loss_with_uncertainty(predictions, targets, num_scales, balance = balance_loss)
            else: 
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

        # if epochs_no_improve == 100:
        #     torch.save(model.state_dict(), join(root_output, "100_model.pth"))

        # if epochs_no_improve == patience:
        #     print("Early stopping triggered.")
        #     break  # Exit the training loop

        # del data_tmp, gt_tmp, augmented_data, augmented_label
        # Clear unused memory and free GPU memory
        # torch.cuda.empty_cache()
        del augmented_data, augmented_label
        # gc.collect()


def main():

    parser = argparse.ArgumentParser(    
                description='Training of 3D U-Net model',
                add_help=True)
    subparsers = parser.add_subparsers()

    parser_conf = subparsers.add_parser("yml", help="Set configurations via yml file")
    parser_conf.add_argument("training_config_file", help='path of training config file (.yml)')
    parser_conf.set_defaults(handler=training_from_yml)
    parser_args = subparsers.add_parser("arg", help="Set configurations from args")
    args = parser.parse_args()
    if hasattr(args, 'handler'):
        args.handler(args)
    else:
        parser.print_help()
if __name__ == '__main__':
    main()

