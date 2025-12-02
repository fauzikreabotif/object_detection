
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

os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import convert_center_to_corners, normalize_bounding_box_center, center_create_3d_grid_gt_separate
from f_utilities import get_voxel_spacing_from_mhd, do_normalization, denormalize_bounding_box_center, reverse_3d_grid_to_real_bboxes
from f_models_dev import Model_anedet, Model_T
import json 
       

def load_jsonnya(add_json):
    with open(add_json, 'r') as f:
        data = json.load(f)
    combined = []
    for item in data:
        # labels = item["labels"]
        bbox = item["bbox"]
        bbox_array = [
            bbox["z_min"], bbox["y_min"], bbox["x_min"],
            bbox["z_max"], bbox["y_max"], bbox["x_max"]
        ]
        # combined.append(labels + bbox_array)
        combined.append(bbox_array)
    
    combined_np = np.array(combined)
    return combined_np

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


def resize_ct_and_boxes_to_target(ct, boxes, target_shape):
    """
    Resize 3D CT image to a target shape, and scale bounding boxes accordingly.
    
    Parameters:
        ct: ndarray, shape (D, H, W)
        boxes: list of [zmin, ymin, xmin, zmax, ymax, xmax]
        target_shape: tuple of ints, desired shape (D', H', W')

    Returns:
        resized_ct: ndarray, shape target_shape
        resized_boxes: list of resized bounding boxes
    """
    original_shape = ct.shape  # (D, H, W)
    scale_factors = [t / o for t, o in zip(target_shape, original_shape)]  # [scale_z, scale_y, scale_x]

    # Resize image with linear interpolation
    ct_resized = resize(ct, target_shape, order=1, mode='edge', anti_aliasing=True, preserve_range=True)

    # Resize boxes
    resized_boxes = []
    for b in boxes:
        zmin, ymin, xmin, zmax, ymax, xmax = b
        zmin = zmin * scale_factors[0]
        ymin = ymin * scale_factors[1]
        xmin = xmin * scale_factors[2]
        zmax = zmax * scale_factors[0]
        ymax = ymax * scale_factors[1]
        xmax = xmax * scale_factors[2]
        resized_boxes.append([zmin, ymin, xmin, zmax, ymax, xmax])

    return ct_resized.astype(ct.dtype), resized_boxes

# root_data = '/mnt/d/Bleeding_DATA/withouthead'
# root_model = '/mnt/d/Bleeding_experiment_ObjDet/experiments/medmodel/v2'
root_data = r'D:\Fracture_dataset\PENGWIN'
root_model = r'\\192.168.10.21\home\Fracture_experiment\revisi_thesis\iso125'
root_group = r'D:\Fracture_dataset\PENGWIN\npz_V2\group_list'

folds = [1,2,3,4,5]
train_list = [[], [3,4,5,6,7,8,9]]
val_list = [[], [10], [2], [4], [6], [8]]
test_list = [[], [1,2], [3,4], [5,6], [7,8], [9,10]]
mode_ = 'val'
if mode_ == 'test':
    glist = test_list 
elif mode_ == 'val': 
    glist = val_list
else:   
    glist = train_list
    
iso_voxspace = 1.25 # in the revision, we use iso_voxspace and 5 folds
resize_image = 1.0
shift_stride = 48  # 🔧 Change this to adjust how much you shift the VOI
voi_size = 96
grid_size = [12]
in_value_range =  [[1,1800]]; out_value_range = [[0,1]]
basic_thres = 0.7
n_model = 'last' # best | last
in_channel_num = n_ch = len(in_value_range)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


for fi in  folds:
    print(f'==================  fold-{fi}  ==================')
    root_output = join(root_model,'test'+str(fi))
    #load the test list name
    in_path_list = []
    for g in glist[fi]:
        with open(join(root_group, f'group{fi}.txt'), 'r') as fp:
            for line in fp:
                in_path_list.append(line.rstrip('\r\n'))

    model = Model_anedet(in_channel_num, activation='exp', aspp = False).to(device)
    model.load_state_dict(torch.load(join(root_output, n_model+"_model.pth")))
    model.eval()
    
    multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
    for it, ids in enumerate(in_path_list):
        # it = 0; ids = in_path_list[it]
        org_volume = io.imread(join(root_data,'train_images', ids + '.mha'), plugin='simpleitk')
        body_mask = np.load(join(root_data,'train_bodymask',  ids+'_body_mask_n_time.npz'))['body_mask']
        #load GT
        gt_bbx = load_jsonnya(join(root_data, 'train_boxes', ids + '.json'))
        
        #revisi: iso : 1.25
        shp = np.array(org_volume.shape)
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data,'train_images', ids + '.mha'))
        print(voxel_spacing)
        voxel_spacing = np.roll(voxel_spacing, 1); #x,y,z --> z,x,y
        shp = np.array([int(np.round(voxel_spacing[0]*shp[0]/iso_voxspace)), int(np.round(voxel_spacing[1]*shp[1]/iso_voxspace)), int(np.round(voxel_spacing[2]*shp[2]/iso_voxspace))]) # target voxel_spacing[0],  #x,y,z --> z,x,y
        
        z, x, y = shp
        org_volume, gt_bbx =  resize_ct_and_boxes_to_target(org_volume, gt_bbx, target_shape = (z, x, y))
        body_mask = resize(body_mask,  (z, x, y), order=1, mode='edge', anti_aliasing=True, preserve_range=True)
        body_mask = np.round(body_mask)
        
        gt_bbx = np.array(gt_bbx)
    
        t = time.time()
        z, x, y = shp = np.array(org_volume.shape)
    
        normalized_volume = np.empty([0, z, x, y]).astype(np.float16)
        for nch in range(n_ch):
            tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch], out_range = out_value_range[nch]).astype(np.float16)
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
                    
                    if voi.shape[1] == 0 or voi.shape[2] == 0 or voi.shape[3] == 0:
                        continue
    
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
    
        del normalized_volume
        times.append(time.time() - t)
        print(f'case- {str(it)} | times- {np.round(times[-1])}')
        multi_classifications.append(confi_hasil.tolist())
        multi_bboxes.append(real_bbx_hasil.tolist())
        multi_gt_bboxes.append(gt_bbx.tolist())
     
    # np.savez(join(root_output, n_model+f'_{basic_thres}_test_withoutnms_wsl.npz'),
    #             confidences = multi_classifications, 
    #             bbox = multi_bboxes, 
    #             gt = multi_gt_bboxes, 
    #             time = times)
    #### Save data
    pickle_path = join(root_output, n_model + f'_shift{shift_stride}_voipad_{basic_thres}_{mode_}_withoutnms.pkl')
    with open(pickle_path, 'wb') as f:
        pickle.dump({
            'confidences': multi_classifications,
            'bbox': multi_bboxes,
            'gt': multi_gt_bboxes,
            'time': times
        }, f)
        