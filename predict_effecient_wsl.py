# -*- coding: utf-8 -*-
"""
Created on Fri Mar 14 14:44:35 2025

@author: rizki
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Sep 13 13:13:30 2024

@author: rizki
"""
import pickle
import numpy as np
import os
from os.path import join
from skimage import io
import SimpleITK as sitk
from skimage.transform import resize
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
from scipy.ndimage import find_objects
import time
import SimpleITK as sitk
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes
from skimage.morphology import ball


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
    
    return bounding_boxes, non_zero_labels


# os.chdir(r'D:\Repositories\yoloDet')
# os.chdir('/mnt/d/Repositories/yoloDet')
import model_scratch
import model_transformer
import data_augmentation
from f_backboneresnet import resnet_scratch, resnet_pretrained, resnet_unet
import f_models_dev

# root_data = r'D:\Bleeding_DATA\withouthead'
# root_model = r'D:\Bleeding_experiment_ObjDet\experiments\anedet_e100_sc_exp'
# root_list_id = r'D:\Bleeding_DATA\split_withouthead'


root_data = '/mnt/d/Bleeding_DATA/withouthead'
root_model = '/mnt/d/Bleeding_experiment_ObjDet/experiments/anedet_e100_sc_exp_fullAggreEnd357b'
aspp = [3,5,7]; swin = False
root_list_id = '/mnt/d/Bleeding_DATA/split_withouthead'
mode_ = 'test'
val_list = [0, 6, 1, 2, 3, 4, 5]
# folds = range(1,7)
folds = [2,3,5,6]
for icase in folds:
    root_output = join(root_model,'test'+str(icase))
    # root_output = r'D:\Repositories\yoloDet\data'
    voi_size = 96
    half_width = int(voi_size*0.5)# // 2
    grid_size = [12]
    # grid_size  = [3, 6, 12]
    # grid_size  = [12, 6, 3] #mutiscales2-retinanet
    in_value_range =  [[0,160],[160,320],[320,480]]
    # in_value_range =  [[-50,500]]
    # in_value_range =  [[50,350]]
    basic_thres = 0.7
    n_model = 'last' # best | last
    
    in_channel_num = n_ch = len(in_value_range)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = f_models_dev.Model_anedet(in_channel_num, aspp = aspp, swinlite = swin).to(device)
    # model = f_models.Model_T(in_channel_num).to(device)
    # model = model_transformer.Model(in_channel_num).to(device)
    # model = resnet_scratch(in_channel_num).to(device)
    # model = resnet_pretrained(in_channel_num).to(device)
    # model = resnet_unet(in_channel_num).to(device)
    # model = model_multiscales.Model_deepest(in_channel_num).to(device)
    # model = model_multiscales2.RetinaNet3DAnchorFree(num_channels=in_channel_num).to(device)
    # model = model_scratch_ch_attention.Model(in_channel_num).to(device)
    # model = model_multiscales.Model(in_channel_num).to(device)
    model.load_state_dict(torch.load(join(root_output, n_model+"_model.pth")))
    model.eval()
    
    if mode_=='val':
        icase = val_list[icase]
    else: 
        mode_ = 'test'

    #load the test list name
    in_path_list = []
    with open(join(root_list_id, f'group_{icase}.txt'), 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))
    
    
    multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
    for it, ids in enumerate(in_path_list):
        org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        org_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
        org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'ori.mhd'))
        gt_bbx, n_labels = extract_real_center_from_mask(org_label)
        gt_bbx = np.array(gt_bbx)
        
        t = time.time()
       
        z, x, y = np.array(org_volume.shape)
        
        normalized_volume = np.empty([0, z, x, y]).astype(np.float16)
        for nch in range(n_ch):#we add a function for multi-channel input. 
            tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch]).astype(np.float16)
            # tmp_normalized_volume[org_mask<1] = 0
            normalized_volume = np.concatenate((normalized_volume, tmp_normalized_volume[np.newaxis, :, :, :]), axis=0)
        del tmp_normalized_volume
        
        # padding 
        pad_width = ((0,0),
                     (0, half_width),
                     (0, half_width),
                     (0, half_width))
        normalized_volume = np.pad(normalized_volume,
                                   pad_width=pad_width,
                                   mode='edge')
        padded_size = normalized_volume.shape[1:]
    
        # get voi settings
        mask_pos = np.where(org_mask > 0)
    
        mask_bounding_box = np.zeros([2, 3], dtype='int')
        mask_bounding_box[0, 0] = np.min(mask_pos[0])
        mask_bounding_box[0, 1] = np.min(mask_pos[1])
        mask_bounding_box[0, 2] = np.min(mask_pos[2])
        mask_bounding_box[1, 0] = np.max(mask_pos[0])
        mask_bounding_box[1, 1] = np.max(mask_pos[1])
        mask_bounding_box[1, 2] = np.max(mask_pos[2])
    
        extract_org = np.array([np.max([0, mask_bounding_box[0, 0] - half_width]),
                                np.max([0, mask_bounding_box[0, 1] - half_width]),
                                np.max([0, mask_bounding_box[0, 2] - half_width])])
    
        voi_num = np.zeros(3, dtype='int')
    
        # print(mask_bounding_box)
    
        voi_num[0] = (mask_bounding_box[1, 0] - extract_org[0] + 1) // half_width - 1
        if (mask_bounding_box[1, 0] - extract_org[0] + 1) % voi_size != 0:
            voi_num[0] += 1
    
        voi_num[1] = (mask_bounding_box[1, 1] - extract_org[1] + 1) // half_width - 1
        if (mask_bounding_box[1, 1] - extract_org[1] + 1) % voi_size != 0:
            voi_num[1] += 1
    
        voi_num[2] = (mask_bounding_box[1, 2] - extract_org[2] + 1) // half_width - 1
        if (mask_bounding_box[1, 2] - extract_org[2] + 1) % voi_size != 0:
            voi_num[2] += 1
    
        total_voi_num = np.prod(voi_num)
    
        # split to VOIs
        # test_data = np.zeros([total_voi_num, n_ch, voi_size, voi_size, voi_size]).astype(np.float16)
        start_pos_s = np.zeros([total_voi_num, 3], dtype=np.uint16)
        voi_cnt = 0
        real_bbx_hasil = []; confi_hasil = []
        for k in range(voi_num[0]):
            z_start = extract_org[0] + half_width * k
            for j in range(voi_num[1]):
                y_start = extract_org[1] + half_width * j
                for i in range(voi_num[2]):
                    x_start = extract_org[2] + half_width * i
                    start_pos_s[voi_cnt] = [z_start, y_start, x_start]
                    voi_cnt += 1
                    
                    test_data =  torch.from_numpy(normalized_volume[:,
                                         z_start:z_start + voi_size,
                                         y_start:y_start + voi_size,
                                         x_start:x_start + voi_size])
                    with torch.no_grad():
                        classification, position = model(test_data.unsqueeze(0).to(device, dtype=torch.float))
                        
                    for i_s, iscale in enumerate(grid_size):
                        clas = classification[i_s][0].cpu().numpy()
                        pos = position[i_s][0].cpu().numpy()
                        if not np.max(clas)>basic_thres:
                            continue
                        real_bbx_hasi, confi_hasi = reverse_3d_grid_to_real_bboxes(
                               pos, clas, grid_size=iscale, mask_shape=(96, 96, 96)
                           )
                        
                        real_bbx_hasi = np.array(real_bbx_hasi)
                        real_bbx_hasi[:,:3] = real_bbx_hasi[:,:3]+[z_start, y_start, x_start]# add with the start potition to get the potition in original input 
                        
                        real_bbx_hasil+=list(real_bbx_hasi)
                        confi_hasil+=confi_hasi

        fil_tresh = np.array(confi_hasil) > basic_thres
        real_bbx_hasil = np.array(real_bbx_hasil, dtype = np.float16)[fil_tresh]
        confi_hasil = np.array(confi_hasil, dtype = np.float16)[fil_tresh]   
        ##################################
        del normalized_volume
        times.append(time.time()-t)
        print(f'fold- {str(icase)} | case- {str(it)} | times- {np.round(times[-1])}')
        multi_classifications.append(confi_hasil.tolist())
        multi_bboxes.append(real_bbx_hasil.tolist())
        multi_gt_bboxes.append(gt_bbx.tolist())
     
    # np.savez(join(root_output, n_model+f'_{basic_thres}_test_withoutnms_wsl.npz'),
    #             confidences = multi_classifications, 
    #             bbox = multi_bboxes, 
    #             gt = multi_gt_bboxes, 
    #             time = times)
    #### Save data
    pickle_path = join(root_output, n_model + f'_{basic_thres}_{mode_}_withoutnms_wsl.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump({
            'confidences': multi_classifications,
            'bbox': multi_bboxes,
            'gt': multi_gt_bboxes,
            'time': times
        }, f)
    