# -*- coding: utf-8 -*-
"""
Created on Mon Oct  7 09:40:54 2024

@author: rizki
"""

import os 
from os.path import join
import numpy as np 
from scipy import ndimage
from skimage import io
import SimpleITK as sitk
import random
from scipy.ndimage import find_objects
import time
os.chdir(r'D:\Repositories\yoloDet')
from functions import ( checkNcreateFolder, load_mhd, do_normalization, 
                       extract_real_center_from_mask, print_progress_bar)



def VOI_extraction(root_data, in_value_range, voi_size = 96, multi_negative = 3):
    n_ch = 1
    half_width = int(voi_size*0.5)
    
    ids = os.path.basename(root_data)
    org_volume,  voxel_spacing = load_mhd(join(root_data, 'original_iso1.0.mhd'))
    org_mask = io.imread(join(root_data,'lung_mask_iso1.0.mhd'), plugin='simpleitk')
    org_label = io.imread(join(root_data,'answer_iso1.0.mhd'), plugin='simpleitk')
    
    z, x, y = np.array(org_volume.shape)
    
    normalized_volume = np.empty([0, z, x, y])
    for nch in range(n_ch):#we add a function for multi-channel input. 
        tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch])
        # tmp_normalized_volume[org_mask<1] = 0
        normalized_volume = np.concatenate((normalized_volume, tmp_normalized_volume[np.newaxis, :, :, :]), axis=0)
    del tmp_normalized_volume
    
    # Padding
    pad_width = ((0, 0), (half_width, half_width), (half_width, half_width), (half_width, half_width))
    normalized_volume_padded = np.pad(normalized_volume, pad_width=pad_width, mode='edge').astype(np.float32)
    padded_size = normalized_volume_padded.shape[1:]
    
    org_label_padded = np.pad(org_label, pad_width= pad_width[1:], mode='constant', constant_values=0)
    org_mask_padded = np.pad(org_mask, pad_width= pad_width[1:], mode='constant', constant_values=0)
    del normalized_volume, org_label, org_mask
    
    # Extract bounding box around lung region in the mask
    lung_slices = find_objects(org_mask_padded > 0)[0]  # Get bounding box of lung mask [0] cz only one
    lung_zmin, lung_zmax = lung_slices[0].start, lung_slices[0].stop
    lung_ymin, lung_ymax = lung_slices[1].start, lung_slices[1].stop
    lung_xmin, lung_xmax = lung_slices[2].start, lung_slices[2].stop
    
    # print([(lung_zmin, lung_zmax), (lung_ymin, lung_ymax), (lung_xmin, lung_xmax)])
    
    # Initialize positive and negative VOI containers
    positive_vois = []; positive_gts = []
    negative_vois = []

    # Extract real centers of objects using extract_real_center_from_mask
    obj_centers, labels = extract_real_center_from_mask(org_label_padded)  # Use this function to get object centers

    for center, n_l in zip(obj_centers,labels):
        cz, cy, cx, depth, height, width = center  # Unpack center coordinates and dimensions
        positive_voi = normalized_volume_padded[:, int(cz-half_width):int(cz+half_width), 
                                          int(cy-half_width):int(cy+half_width), 
                                          int(cx-half_width):int(cx+half_width)]
        positive_vois.append(positive_voi)
        
        positive_gt = org_label_padded[int(cz-half_width):int(cz+half_width), 
                                          int(cy-half_width):int(cy+half_width), 
                                          int(cx-half_width):int(cx+half_width)]
        # positive_gts.append(positive_gt==n_l)
        positive_gts.append(positive_gt) #default
        
    # Extract negative VOIs (random locations inside lung mask, avoiding objects)
    num_objects = len(obj_centers)
    # num_negative_vois = num_objects * multi_negative  # 3 negative VOIs per object by default
    num_negative_vois = multi_negative  # 3 negative VOIs per object by default

    # Loop to get negative VOIs
    for _ in range(num_negative_vois):
        while True:
            # Generate random center inside the lung bounding box
            rand_cz = random.randint(lung_zmin + half_width, lung_zmax - half_width)
            rand_cy = random.randint(lung_ymin + half_width, lung_ymax - half_width)
            rand_cx = random.randint(lung_xmin + half_width, lung_xmax - half_width)

            # Check that the negative VOI does not contain any target object pixels from org_label_padded
            overlap = False
            negative_voi = org_label_padded[int(rand_cz-half_width):int(rand_cz+half_width),
                                            int(rand_cy-half_width):int(rand_cy+half_width),
                                            int(rand_cx-half_width):int(rand_cx+half_width)]
            
            # If any pixel inside the selected VOI is not zero, then there is overlap with the target object
            if np.any(negative_voi > 0):
                overlap = True

            if not overlap:  # If no overlap, extract the negative VOI
                negative_voi = normalized_volume_padded[:, int(rand_cz - half_width):int(rand_cz + half_width),
                                                        int(rand_cy - half_width):int(rand_cy + half_width),
                                                        int(rand_cx - half_width):int(rand_cx + half_width)]
                negative_vois.append(negative_voi)
                break

    return np.array(positive_vois), np.array(positive_gts), np.array(negative_vois), ids


root_data = r'\\192.168.10.21\WorkShare\LungCT_1mm_180913'
path_output = r'D:\LIDC-IDRI_Data'
in_value_range = [[-1000, 0]]
voi_size = 128
multi_negative = 3
#load the train list name
train_list = []
with open(join(path_output, 'LungCT_1mm_180913_training_list_LIDC.txt'), 'r') as fp:
    for line in fp:
        train_list.append(line.rstrip('\r\n'))

#load the validation list name
validation_list = []
with open(join(path_output, 'LungCT_1mm_180913_validation_LIDC_list.txt'), 'r') as fp:
    for line in fp:
        validation_list.append(line.rstrip('\r\n'))

for ti in range(len(train_list)): #268--fail
    # time.sleep(1)  # Simulating a time-consuming process
    print_progress_bar(ti, len(train_list))
    # extract npz for training
    # ti = 0
    path_data = join(root_data, train_list[ti])
    positive_vois, positive_gts, negative_vois, ids = VOI_extraction(path_data, in_value_range, voi_size = voi_size, multi_negative = multi_negative)
    
    # save the individual voi to individual .npz file
    # positive case
    add_output = join(path_output, 'training_npz', 'positive_vois')
    checkNcreateFolder(add_output)
    num_g = positive_gts.shape[0]
    for ig in range(num_g):
        np.savez(join(add_output,  f"{ids}_voi_{ig}.npz"), ct = positive_vois[ig], gt = positive_gts[ig])

    # positive case
    add_output = join(path_output, 'training_npz', 'negative_vois')
    checkNcreateFolder(add_output)
    num_n = negative_vois.shape[0]
    for ii in range(num_n):
        np.savez(join(add_output,  f"{ids}_voi_{ii}.npz"), ct = negative_vois[ii])



print('Validation process -->> ')
for ti in range(len(validation_list)):
    # time.sleep(1)  # Simulating a time-consuming process
    print_progress_bar(ti, len(validation_list))
    # extract npz for training
    # ti = 0
    path_data = join(root_data, validation_list[ti])
    positive_vois, positive_gts, negative_vois, ids = VOI_extraction(path_data, in_value_range, voi_size = voi_size, multi_negative = multi_negative)
    
    # save the individual voi to individual .npz file
    # positive case
    add_output = join(path_output, 'validation_npz', 'positive_vois')
    checkNcreateFolder(add_output)
    num_g = positive_gts.shape[0]
    for ig in range(num_g):
        np.savez(join(add_output,  f"{ids}_voi_{ig}.npz"), ct = positive_vois[ig], gt = positive_gts[ig])

    # positive case
    add_output = join(path_output, 'validation_npz', 'negative_vois')
    checkNcreateFolder(add_output)
    num_n = negative_vois.shape[0]
    for ii in range(num_n):
        np.savez(join(add_output,  f"{ids}_voi_{ii}.npz"), ct = negative_vois[ii])



#=========  code for augmenting the validation voi  ===========
# =============================================================
import os 
import numpy as np
os.chdir (r'D:\Repositories\yoloDet')
from create_voi_for_bleeding_det import create_voi_data_multilayers
from data_augmentation import get_data

add_valdata = r'D:\LIDC-IDRI_Data\combined_oneNPZ\validation_data_for_3d_unet_60_w128_aug0.npz' 
data = np.load(add_valdata)

org_data, org_labels = get_data(data['data'][:,np.newaxis,...], data['label'][:,np.newaxis,...], voi_size=96, augmentation_num=4,
          shift_max=16, do_zoom=False, do_rotation90=True,
          do_big_aug=False, shuffle=True)

org_data = org_data.astype(np.float32)[:,0,:,:,:]
org_labels = org_labels.astype(np.uint8)[:,0,:,:,:]

np.savez_compressed(r'D:\LIDC-IDRI_Data\combined_oneNPZ\validation_data_for_3d_unet_60_w96_aug4.npz',
                    data=org_data,
                    label=org_labels)



