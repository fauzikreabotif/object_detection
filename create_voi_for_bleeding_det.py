# -*- coding: utf-8 -*-
"""
Created on Tue Sep 10 08:37:22 2024

@author: rizki
"""

import argparse
import csv
import numpy as np
import os
from os.path import join
from scipy import ndimage
from skimage import io

def checkNcreateFolder(check_path):
    if not os.path.exists(check_path):
        os.makedirs(check_path)
                
def _get_gravities_from_label_data(label_volume):

    binary_volume = (label_volume > 0).astype(np.uint8)
    label_num = np.max(label_volume)
    label_idxs = np.arange(1, label_num + 1)
    gravities = np.array(ndimage.center_of_mass(binary_volume,
                                                label_volume,
                                                label_idxs))
    gravities = np.round(gravities).astype(np.uint16)

    return gravities


def _get_voi_array_from_padded_volume_multilayers(padded_volume, pos, voi_size):

    ret = np.zeros([pos.shape[0], padded_volume.shape[0], voi_size, voi_size, voi_size])

    for n in range(pos.shape[0]):
        ret[n] = np.copy(padded_volume[:, 
                                       pos[n][1]:pos[n][1] + voi_size,
                                       pos[n][2]:pos[n][2] + voi_size,
                                       pos[n][3]:pos[n][3] + voi_size])

    return ret


def _create_voi_data_for_each_label_multilayers(org_volume, org_label, voi_size=64):

    half_width = voi_size // 2
    margin = half_width

    # get garivies of label
    gravities = _get_gravities_from_label_data(org_label)

    # padding
    padding_size = half_width
    pad_width = ((0,0),       #--for layers
                 (padding_size, padding_size),
                 (padding_size, padding_size),
                 (padding_size, padding_size))
    normalized_vol = np.pad(org_volume,
                            pad_width=pad_width,
                            mode='edge')
    label_volume = np.pad(org_label,
                          pad_width=pad_width,
                          mode='constant',
                          constant_values=0)
    # label_volume[label_volume > 0] = 1

    org_voi = _get_voi_array_from_padded_volume_multilayers(normalized_vol, gravities, voi_size)
    label_voi = _get_voi_array_from_padded_volume_multilayers(label_volume, gravities, voi_size)

    return org_voi, label_voi


def do_normalization(in_volume, in_range, out_range=[0.0, 1.0]):
    dst_volume = np.copy(in_volume)

    slope = (float(out_range[1]) - float(out_range[0]))\
            / (float(in_range[1]) - float(in_range[0]))

    dst_volume = (dst_volume.astype(np.float64) - float(in_range[0])) * slope \
                 + float(out_range[0])

    dst_volume[dst_volume < out_range[0]] = out_range[0]
    dst_volume[dst_volume > out_range[1]] = out_range[1]

    return dst_volume


def create_voi_data_multilayers(root_data, in_path_list_file_name, out_folder_name,
                    voi_size=64, value_ranges=[[50, 350], [-800, 1200]]):
    
    fold = os.path.splitext(os.path.basename(in_path_list_file_name))[0]
    
    # checkNcreateFolder(out_folder_name)  
    ch_n = len(value_ranges)
    # load case list
    in_path_list = []
    with open(in_path_list_file_name, 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))
    
    org_voi = np.empty([0, ch_n, voi_size, voi_size, voi_size]).astype(np.float32)
    label_voi = np.empty([0, 1, voi_size, voi_size, voi_size]).astype(np.uint8)
    total_steps = len(in_path_list)
    for i, in_path in enumerate(in_path_list):
        # in_path = in_path_list[0]
        progress = '=' * (i + 1) + '>>'
        spaces = ' ' * (total_steps - i - 1)  # Fill the remaining spaces
        print(f'\r|{progress}{spaces}| {i+1}/{total_steps}', end='', flush=True)
           
        # in_volume_file_name = os.path.join(root_data, in_path, "ori.mhd")
        # in_label_file_name = os.path.join(root_data, in_path, "gt.mhd")
        in_volume_file_name = os.path.join(root_data, in_path, "iso_original.mhd")
        in_label_file_name = os.path.join(root_data, in_path, "iso_bleeeding_label_adjusted.mhd")

        org_volume = io.imread(in_volume_file_name, plugin='simpleitk')
        org_label = io.imread(in_label_file_name, plugin='simpleitk')

        #================================================
        z,x,y = np.shape(org_volume)
        normalized_volume = np.empty([0, z, x, y])
        # normalized_volume = np.empty([0, z, x, y], dtype='float32')
        for nch in range(ch_n):#we add a function for multi-channel input. 
            tmp_normalized_volume = do_normalization(org_volume, value_ranges[nch])
            normalized_volume = np.concatenate((normalized_volume, tmp_normalized_volume[np.newaxis, :, :, :]), axis=0)
        del org_volume ; del tmp_normalized_volume 
        
        org_label = org_label[np.newaxis,:,:,:]
        tmp_fusion_voi, tmp_label = _create_voi_data_for_each_label_multilayers(normalized_volume,
                                                            org_label,
                                                            voi_size)
        
        
        label_voi = np.concatenate((label_voi, tmp_label.astype(np.uint8)), axis=0)
        org_voi = np.concatenate((org_voi, tmp_fusion_voi.astype(np.float32)), axis=0)
        # print(org_voi.dtype)
        # print(np.shape(org_voi))
        del org_label, tmp_fusion_voi, tmp_label
        
    np.savez_compressed(out_folder_name, data=org_voi, label=label_voi)
    print(f'\r{"=" * total_steps}>> ✓ [Done] - saved npz ')

# root_data = r'D:\Bleeding_DATA'
# in_path_list_file_name = r'D:\Bleeding_experiment_2phase\split_data\group_1.txt'
# out_folder_name = r'D:\Bleeding_experiment_2phase\train_data_npz_multi'
# voi_size = 64
# value_ranges = [[0,160],[160,320],[320,480]] #[[-50, 500]]
# create_voi_data_multilayers(root_data,
#                             in_path_list_file_name,
#                             out_folder_name,
#                             voi_size,
#                             value_ranges, 
#                             )

def main():

    parser = argparse.ArgumentParser(
                description='Create VOI data for lesion detection using 3D U-Net',
                add_help=True)
    parser.add_argument('root_data',
                        help='root of the data')
    parser.add_argument('in_path_list',
                        help='File name of input path list (.csv format)')
    parser.add_argument('out_file_name',
                        help='File name of output data (.npz format)')
    parser.add_argument('-v', '--voi_size', help='Size of cubic VOI',
                        type=int, default=128)
    parser.add_argument('-r', '--in_value_range', nargs=2, action='append',
                        help='Range of voxel values to be normalized ([min, max] => [0, 1])',
                        type=int)  # -r 0 0 -r 0 0 -r 0 0

    args = parser.parse_args()
    # print(f"Range of voxel values to be normalized: {args.in_value_range}")
    print('range values -->>>>>>>>> <<<<<<<<<<<<--')
    for i in args.in_value_range:
        print(i)
    print('-->>>>>>>>> <<<<<<<<<<<<--')
    print(len(args.in_value_range))

    create_voi_data_multilayers(args.root_data,
                                args.in_path_list,
                                args.out_file_name,
                                args.voi_size,
                                args.in_value_range, 
                                )
   

if __name__ == "__main__":
    main()