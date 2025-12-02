# -*- coding: utf-8 -*-
"""
Created on Fri Mar 14 14:44:35 2025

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

os.chdir(r'D:\Repositories\yoloDet')

from f_utilities import convert_center_to_corners, normalize_bounding_box_center, center_create_3d_grid_gt_separate, extract_real_center_from_mask
from f_utilities import get_voxel_spacing_from_mhd, do_normalization, denormalize_bounding_box_center, reverse_3d_grid_to_real_bboxes
from f_utilities import remove_small_boxes, nms_3d_optimized_GPU
from f_models_dev import Model_anedet


def pad_to_shape(volume, target_shape=(96,96,96)):
    # volume shape is [C, D, H, W]
    c, d, h, w = volume.shape
    pad_d = target_shape[0] - d
    pad_h = target_shape[1] - h
    pad_w = target_shape[2] - w
    if pad_d < 0 or pad_h < 0 or pad_w < 0:
        raise ValueError("VOI size exceeds target shape.")
    
    pad_width = ((0, 0),
                 (0, pad_d),
                 (0, pad_h),
                 (0, pad_w))
    
    return np.pad(volume, pad_width, mode='edge')

# os.chdir(r'D:\Repositories\yoloDet')
# os.chdir('/mnt/d/Repositories/yoloDet')
root_data = r'D:\Bleeding_DATA\withouthead'
root_model = r'D:\Bleeding_experiment_ObjDet\experiments\anedet_e100_sc_exp_fullAggreEnd369'
root_list_id = r'D:\Bleeding_DATA\split_withouthead'#---> list IDs in txt

# root_data = '/mnt/d/Bleeding_DATA/withouthead' ##--> the place of the dataset
# root_model = '/mnt/d/Bleeding_experiment_ObjDet/experiments/anedet_e100_sc_exp'
# root_model = '/mnt/d/Bleeding_experiment_ObjDet/experiments/anedet_e100_sc_exp_fullAggreEnd369'
aspp = [3,6,9]; swin = False
grid_size = [12]
voi_size = 96
activation = 'exp'
in_value_range =  [[0,160],[160,320],[320,480]]

# root_list_id = '/mnt/d/Bleeding_DATA/split_withouthead' #---> list IDs in txt
mode_ = 'test'
shift_stride = 48  # 🔧 Change this to adjust how much you shift the VOI
basic_thres = 0.7
n_model = 'last' # best | last

val_list = [0, 6, 1, 2, 3, 4, 5]
folds = range(1,7)

post_processing = True
# folds = [1]
for icase in folds:
    # icase = folds[0]
    root_output = join(root_model,'test'+str(icase))
    # root_output = r'D:\Repositories\yoloDet\data'

    in_channel_num = n_ch = len(in_value_range)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Model_anedet(in_channel_num,activation=activation, aspp = aspp).to(device)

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
        # it=0;ids = in_path_list[it]
        org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        body_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
        org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
        multi_mask = io.imread(join(root_data, ids, 'mutimask.mhd'), plugin='simpleitk')
        
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'ori.mhd'))
        gt_bbx, n_labels = extract_real_center_from_mask(org_label)
        gt_bbx = np.array(gt_bbx)

        t = time.time()
        z, x, y = np.array(org_volume.shape)

        normalized_volume = np.empty([0, z, x, y]).astype(np.float16)
        for nch in range(n_ch):
            tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch]).astype(np.float16)
            normalized_volume = np.concatenate((normalized_volume, tmp_normalized_volume[np.newaxis]), axis=0)
        del tmp_normalized_volume

        mask_pos = np.where(body_mask > 0)
        mask_bounding_box = np.array([[np.min(mask_pos[0]), np.min(mask_pos[1]), np.min(mask_pos[2])],
                                    [np.max(mask_pos[0]), np.max(mask_pos[1]), np.max(mask_pos[2])]])

        extract_org = np.maximum(mask_bounding_box[0] - voi_size, 0)

        voi_num = (mask_bounding_box[1] - extract_org + 1) // shift_stride
        voi_num += ((mask_bounding_box[1] - extract_org + 1) % voi_size != 0)

        total_voi_num = np.prod(voi_num)
        start_pos_s = np.zeros([total_voi_num, 3], dtype=np.uint16)

        voi_cnt = 0
        real_bbx_hasil = []
        confi_hasil = []

        for k in range(voi_num[0]):
            z_start = extract_org[0] + shift_stride * k
            for j in range(voi_num[1]):
                y_start = extract_org[1] + shift_stride * j
                for i in range(voi_num[2]):
                    x_start = extract_org[2] + shift_stride * i
                    start_pos_s[voi_cnt] = [z_start, y_start, x_start]
                    voi_cnt += 1

                    voi = normalized_volume[:,
                        z_start:z_start + voi_size,
                        y_start:y_start + voi_size,
                        x_start:x_start + voi_size]

                    if voi.shape[1:] != (voi_size, voi_size, voi_size):
                        voi = pad_to_shape(voi, (voi_size, voi_size, voi_size))

                    test_data = torch.from_numpy(voi)
                    with torch.no_grad():
                        classification, position = model(test_data.unsqueeze(0).to(device, dtype=torch.float))

                    for i_s, iscale in enumerate(grid_size):
                        clas = classification[i_s][0].cpu().numpy()
                        pos = position[i_s][0].cpu().numpy()
                        if not np.max(clas) > basic_thres:
                            continue
                        real_bbx_hasi, confi_hasi = reverse_3d_grid_to_real_bboxes(
                            pos, clas, grid_size=iscale, mask_shape=(voi_size, voi_size, voi_size))

                        real_bbx_hasi = np.array(real_bbx_hasi)
                        real_bbx_hasi[:, :3] += [z_start, y_start, x_start]

                        real_bbx_hasil += list(real_bbx_hasi)
                        confi_hasil += confi_hasi

        fil_tresh = np.array(confi_hasil) > basic_thres
        real_bbx_hasil = np.array(real_bbx_hasil, dtype=np.float16)[fil_tresh]
        confi_hasil = np.array(confi_hasil, dtype=np.float16)[fil_tresh]

        
    #===================================================================================
    #====================== Post-Processing ========================
    #===================================================================================


    if post_processing:
        
        s = confi_hasil>0.95
        p_classifications = confi_hasil[s]
        p_bboxes = real_bbx_hasil[s]
        
        p_bboxes, p_classifications = remove_small_boxes(p_bboxes, p_classifications, min_size=5)
        
        ss = []
        for ik, bbi in  enumerate(p_bboxes):
            bbi = np.int16(np.round(bbi[:3]))
            if bbi[0]>z-1 or  bbi[1]>x-1 or bbi[2]>y-1:
                continue
            if body_mask[bbi[0], bbi[1], bbi[2]] == 1:
            # if body_mask[bbi[0], bbi[1], bbi[2]] == 1 and multi_mask[bbi[0], bbi[1], bbi[2]] == 0:
                ss.append(ik)
        ss = np.array(ss)
        confident = p_classifications[ss]
        bbx_center = p_bboxes[ss]
        
        threshold = 0.3 # Adjust this to what you want (e.g., overlap 30% ->> >30% will be eliminate)
        ss = []
        for ik, bbi in enumerate(p_bboxes):
            # Get the bounding box coordinates (round and clip to image size)
            bbi = convert_center_to_corners(bbi)
            z_min = max(0, int(np.floor(bbi[0])))
            x_min = max(0, int(np.floor(bbi[1])))
            y_min = max(0, int(np.floor(bbi[2])))
        
            z_max = min(z, int(np.ceil(bbi[3])))
            x_max = min(x, int(np.ceil(bbi[4])))
            y_max = min(y, int(np.ceil(bbi[5])))
        
            # Extract the mask region corresponding to this box
            mask_crop = multi_mask[z_min:z_max, x_min:x_max, y_min:y_max]
        
            # Calculate overlap
            overlap_voxels = np.sum(mask_crop > 0)
            total_voxels = mask_crop.size
        
            # Avoid zero division
            if total_voxels == 0:
                overlap_ratio = 0
            else:
                overlap_ratio = overlap_voxels / total_voxels
        
            # If overlap is low enough, keep the box
            if overlap_ratio < threshold:
                ss.append(ik)
        ss = np.array(ss)
        p_classifications = p_classifications[ss]
        p_bboxes = p_bboxes[ss]
    
        #======= calculate mns
        bounding_boxes_gpu = torch.tensor(p_bboxes, dtype=torch.float32).cuda().to(device)
        classifications_gpu = torch.tensor(p_classifications, dtype=torch.float32).cuda().to(device)
        keep = nms_3d_optimized_GPU(bounding_boxes_gpu, classifications_gpu, iou_threshold=0.1)
        keep = keep.cpu().numpy()
        bbx_center = p_bboxes[keep]
        confi_hasil  = p_classifications[keep]
    
    
    
    del normalized_volume
    times.append(time.time() - t)
    print(f'fold- {str(icase)} | case- {str(it)} | times- {np.round(times[-1])}')
    multi_classifications.append(confi_hasil.tolist())
    multi_bboxes.append(bbx_center.tolist())
    multi_gt_bboxes.append(gt_bbx.tolist())
    
    
    # np.savez(join(root_output, n_model+f'_{basic_thres}_test_withoutnms_wsl.npz'),
    #             confidences = multi_classifications, 
    #             bbox = multi_bboxes, 
    #             gt = multi_gt_bboxes, 
    #             time = times)
    #### Save data
    pickle_path = join(root_output, n_model + f'_shift{shift_stride}_voipad_{basic_thres}_{mode_}_withnms_wsl.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump({
            'confidences': multi_classifications,
            'bbox': multi_bboxes,
            'gt': multi_gt_bboxes,
            'time': times
        }, f)
    



