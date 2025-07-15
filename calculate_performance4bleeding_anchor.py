# -*- coding: utf-8 -*-
"""
Created on Fri Sep 13 13:13:30 2024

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

def reverse_3d_grid_to_real_bboxes_with_anchors( position_gt, classification_gt, grid_size=12, mask_shape=(96, 96, 96), anchors=None):
    """
    Convert the 3D grid back into a list of real bounding boxes, taking anchors into account.
    
    Args:
        position_gt: Ground truth tensor of size (grid_size, grid_size, grid_size, num_anchors, 6) with 
                     normalized center coordinates and dimensions.
        classification_gt: Ground truth tensor of size (grid_size, grid_size, grid_size, num_anchors, 1) 
                           indicating object existence for each anchor.
        grid_size: Number of cells in each dimension (e.g., 12 for a 12x12x12 grid).
        mask_shape: The shape of the original mask (depth, height, width) before normalization.
        anchors: List of anchor box dimensions (depth, height, width), normalized to the grid size.
    
    Returns:
        A list of real bounding boxes in the format [(center_z, center_y, center_x, depth, height, width)].
    """
    bboxes = []
    confidences = []
    num_anchors = len(anchors) if anchors else 1  # Default to 1 anchor if not provided
    
    # Iterate through the grid cells
    for z in range(grid_size):
        for y in range(grid_size):
            for x in range(grid_size):
                # Iterate over anchors in the current grid cell
                for a in range(num_anchors):
                    # Check if there is an object in the current grid cell for the current anchor
                    if classification_gt[z, y, x, a] > 0:
                        # Extract normalized center and dimensions from position_gt
                        norm_center_z, norm_center_y, norm_center_x, norm_depth, norm_height, norm_width = position_gt[z, y, x, a]
                        
                        # Get anchor dimensions (depth, height, width) normalized to grid size
                        anchor_depth, anchor_height, anchor_width = anchors[a] if anchors else (1, 1, 1)
                        
                        # Adjust dimensions using the anchor
                        real_depth = norm_depth * anchor_depth * mask_shape[0] / grid_size
                        real_height = norm_height * anchor_height * mask_shape[1] / grid_size
                        real_width = norm_width * anchor_width * mask_shape[2] / grid_size
                        
                        # Denormalize the center coordinates
                        real_center_z = (z + norm_center_z) * mask_shape[0] / grid_size
                        real_center_y = (y + norm_center_y) * mask_shape[1] / grid_size
                        real_center_x = (x + norm_center_x) * mask_shape[2] / grid_size
                        
                        # Append the denormalized bounding box to the list
                        bbox = (real_center_z, real_center_y, real_center_x, real_depth, real_height, real_width)
                        bboxes.append(bbox)
                        confidences.append(classification_gt[z, y, x, a])
    
    return bboxes, confidences



def create_gt_masks_for_case(gt_labels):
    """
    Create ground truth masks and radii for a single case.

    Args:
        gt_labels (numpy array): 3D ground truth label volume with dimensions (D, H, W).
                                 Each unique integer corresponds to a label (0 is background).

    Returns:
        list: Pixel positions for each label in the case (excluding background).
              Each element is a numpy array of shape (num_pixels, 3) representing (z, y, x).
        numpy array: Radii for each label in the case. Array of shape (num_labels,).
    """
    case_masks = []  # To store masks for this case
    case_radii = []  # To store radii for this case

    # Get unique labels, ignoring the background (label 0)
    unique_labels = np.unique(gt_labels)
    unique_labels = unique_labels[unique_labels != 0]

    for label in unique_labels:
        # Get the positions of all pixels belonging to this label
        label_positions = np.argwhere(gt_labels == label)  # Shape: (num_pixels, 3)
        case_masks.append(label_positions)

        # Compute the center of gravity
        cog = label_positions.mean(axis=0)

        # Calculate the radius (max distance from COG to any pixel in the region)
        distances = np.sqrt(np.sum((label_positions - cog) ** 2, axis=1))
        radius = distances.max()
        case_radii.append(radius)

    return case_masks, np.array(case_radii)
 


os.chdir(r'D:\Repositories\yoloDet')
# os.chdir('/mnt/d/Repositories/yoloDet')
from f_models import Model_anedet_Anchors
anchors= [(1.5, 1.5, 1.5), (5.5, 5.5, 5.5), (12, 12, 12)]
root_data = r'D:\Bleeding_DATA\withouthead'
for icase in range(1, 7):
    # icase = 1
    root_output = r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\real_bleeding_experiments\anedet_anchor\test'+str(icase)
    # root_output = r'D:\Repositories\yoloDet\data'
    voi_size = 96
    half_width = int(voi_size*0.5)# // 2
    grid_size = [12]
    # grid_size  = [3, 6, 12]
    # grid_size  = [12, 6, 3] #mutiscales2-retinanet
    in_value_range =  [[0,160],[160,320],[320,480]]
    # in_value_range =  [[-50,500]]
    # in_value_range =  [[50,350]]
    basic_thres = 0.8
    n_model = 'last' # best | last
    
    in_channel_num = n_ch = len(in_value_range)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model_anedet_Anchors(in_channel_num, num_anchors=len(anchors)).to(device)
    model.load_state_dict(torch.load(join(root_output, n_model+"_model.pth")))
    model.eval()
    
    
    #load the test list name
    in_path_list = []
    with open(f'D:\Bleeding_DATA\split_withouthead\group_{icase}.txt', 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))
    
    
    multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
    for it, ids in enumerate(in_path_list):
    # for it in range(9,12):
        print(it)
        # it = 0; ids = in_path_list[it]
        org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        org_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
        org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'ori.mhd'))
        
        gt_masks, gt_radii = create_gt_masks_for_case(org_label)
        # org_mask = post_process_lung_mask(org_mask>0, structure_size=5)
        
        t = time.time()
        gt_bbx, n_labels = extract_real_center_from_mask(org_label)
        gt_bbx = np.array(gt_bbx)
        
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
                        real_bbx_hasi, confi_hasi = reverse_3d_grid_to_real_bboxes_with_anchors(
                               pos, clas, grid_size=iscale, mask_shape=(96, 96, 96), anchors = anchors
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
        multi_classifications.append(confi_hasil)
        multi_bboxes.append(real_bbx_hasil)
        multi_gt_bboxes.append(gt_bbx)
        
    np.savez(join(root_output, n_model+f'_{basic_thres}_test_withoutnms.npz'), confidences = multi_classifications, bbox = multi_bboxes, gt = multi_gt_bboxes, time = times)
    