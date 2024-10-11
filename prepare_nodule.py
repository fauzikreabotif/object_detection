# -*- coding: utf-8 -*-
"""
Created on Tue Sep 10 20:49:37 2024

@author: rizki
"""

import numpy as np
import os
from os.path import join
from skimage import io
import pandas
import SimpleITK as sitk
from skimage.transform import resize
from scipy.ndimage import binary_dilation, generate_binary_structure
from skimage.morphology import convex_hull_image

def do_normalization(in_volume, in_range, out_range=[0.0, 1.0]):
    dst_volume = np.copy(in_volume)
    slope = (float(out_range[1]) - float(out_range[0]))\
            / (float(in_range[1]) - float(in_range[0]))
    dst_volume = (dst_volume.astype(np.float64) - float(in_range[0])) * slope \
                 + float(out_range[0])
    dst_volume[dst_volume < out_range[0]] = out_range[0]
    dst_volume[dst_volume > out_range[1]] = out_range[1]
    return dst_volume


def resize_image(ct_image, target_size, order = 1):
    resized_image = resize(ct_image.astype(np.float16), target_size, order=order)# 
    return resized_image

def resize_labeled_image_to_size(labeled_image, target_size):
    # Initialize an empty array to store resized labeled image
    resized_labels = np.zeros(target_size)
    # Get unique labels in the original labeled image
    unique_labels = np.unique(labeled_image)
    # Iterate over each unique label
    for ilabel in unique_labels:
        if ilabel == 0:
            continue
        # Create a binary mask for the current label
        mask = labeled_image == ilabel
        resized_mask = resize(mask*1.0, target_size, order=1)
        resized_labels[resized_mask > 0.5] = ilabel
    return resized_labels.astype(np.uint8)

def worldToVoxelCoord(worldCoord, origin, spacing):
    stretchedVoxelCoord = np.absolute(worldCoord - origin)
    voxelCoord = stretchedVoxelCoord / spacing
    return voxelCoord

def find_file(root_folder, target_file):
    for root, dirs, files in os.walk(root_folder):
        if target_file in files:
            # Return the full path to the found file
            return os.path.join(root, target_file)
    return None  # Return None if the file is not found

def load_itk_image(filename):
    with open(filename) as f:
        contents = f.readlines()
        line = [k for k in contents if k.startswith('TransformMatrix')][0]
        transformM = np.array(line.split(' = ')[1].split(' ')).astype('float')
        transformM = np.round(transformM)
        if np.any(transformM!=np.array([1, 0, 0, 0, 1, 0, 0, 0, 1])):
            isflip = True
        else:
            isflip = False

    itkimage = sitk.ReadImage(filename)
    numpyImage = sitk.GetArrayFromImage(itkimage)
     
    numpyOrigin = np.array(list(reversed(itkimage.GetOrigin())))
    numpySpacing = np.array(list(reversed(itkimage.GetSpacing())))
     
    return numpyImage, numpyOrigin, numpySpacing, isflip

def get_voxel_spacing_from_mhd(mhd_file_name):

    reader = sitk.ImageFileReader()
    reader.SetFileName(mhd_file_name)
    reader.ReadImageInformation()

    return reader.GetSpacing()

def process_mask(mask):
    convex_mask = np.copy(mask)
    for i_layer in range(convex_mask.shape[0]):
        mask1  = np.ascontiguousarray(mask[i_layer])
        if np.sum(mask1) > 0:
            mask2 = convex_hull_image(mask1)
            if np.sum(mask2) > 1.5 * np.sum(mask1):
                mask2 = mask1
        else:
            mask2 = mask1
        convex_mask[i_layer] = mask2
    struct = generate_binary_structure(3, 1)
    dilatedMask = binary_dilation(convex_mask, structure=struct, iterations=10)
    return dilatedMask

def preprocessing(org_volume, LMask, spacing, target_resolution):
    #start preprocessing
    target_size = np.round(np.array(org_volume.shape)*spacing/target_resolution).astype('int')
    
    m1 = LMask==3
    m2 = LMask==4
    # LMask = m1+m2
    
    dm1 = process_mask(m1)
    dm2 = process_mask(m2)
    dilatedMask = dm1 + dm2
    LMask = m1 + m2
    # extramask = dilatedMask ^ LMask  # '-' substration is deprecated in numpy, use '^'
    org_volume = org_volume*dilatedMask
    
    org_volume = resize_image(org_volume, target_size, order = 1)
    
    xx,yy,zz= np.where(LMask)
    box = np.array([[np.min(xx),np.max(xx)],[np.min(yy),np.max(yy)],[np.min(zz),np.max(zz)]])
    box = box*np.expand_dims(spacing,1)/np.expand_dims(target_resolution,1)
    box = np.floor(box).astype('int')
    margin = 5
    extendbox = np.vstack([np.max([[0,0,0],box[:,0]-margin],0),np.min([target_size,box[:,1]+2*margin],axis=0).T]).T
    
    org_volume = org_volume[extendbox[0,0]:extendbox[0,1],
                            extendbox[1,0]:extendbox[1,1],
                            extendbox[2,0]:extendbox[2,1]]
    
    
    org_volume = org_volume[np.newaxis,...]
    return org_volume, extendbox

def adapt_gt(annos, ids, spacing, target_resolution, extendbox):
    # find label
    this_annos = np.copy(annos[annos[:,0] == ids])
    
    label = []
    if len(this_annos)>0:
        for c in this_annos:   # unit in mm  -->  voxel
            pos = worldToVoxelCoord(c[1:4][::-1], origin=origin, spacing=spacing)  # (z,y,x)
            if isflip:
                pos[1:] = LMask.shape[1:3] - pos[1:]   # flip in y and x coordinates
            d = c[4]/spacing[1]
            try:
                malignancy = int(c[5])
            except IndexError:
                malignancy = 0
            # label.append(np.concatenate([pos,[d],[malignancy]]))  # (z,y,x,d,malignancy)
            label.append(np.concatenate([pos,[d]]))  # (z,y,x,d)
        
    label = np.array(label)
    
    if len(label)==0:
        # label2 = np.array([[0,0,0,0,0]])
        label2 = np.array([[0,0,0,0]])
    else:
        label2 = np.copy(label).T
        label2[:3] = label2[:3]*np.expand_dims(spacing,1)/np.expand_dims(target_resolution,1)
        label2[3] = label2[3]*spacing[1]/target_resolution[1]
        label2[:3] = label2[:3]-np.expand_dims(extendbox[:,0],1)
        # label2 = label2[:5].T   #(z,y,x,d,malignancy)
        label2 = label2[:4].T   #(z,y,x,d)
    return label2
    

luna_root = r'D:\LUNA16\allset'
luna_label = r'D:\LUNA16\annotations.csv'
luna_list = r'D:\tmp\nodule\train_fold1.txt'
luna_segment = 'D:\LUNA16\seg-lungs-LUNA16'

in_range = [-1000, 0]
islabel = True
isClean = True
target_resolution = np.array([1, 1, 1])

in_path_list = []
with open(luna_list, 'r') as fp:
    for line in fp:
        in_path_list.append(line.rstrip('\r\n'))
        
annos = np.array(pandas.read_csv(luna_label))

for i, ids in enumerate(in_path_list) :
    i = 0; ids = in_path_list[i]
    ids_file = find_file(luna_root, ids+'.mhd')
    
    org_volume, origin, spacing, isflip = load_itk_image(ids_file)
    if isflip:
        org_volume = org_volume[:,::-1,::-1]
    org_volume = do_normalization(org_volume, in_range, out_range=[0.0, 1.0])
    
    # Load mask, and calculate extendbox from the mask
    LMask, origin, spacing, isflip = load_itk_image(join(luna_segment, ids+'.mhd'))
    if isflip:
        LMask = LMask[:,::-1,::-1]
    
    #start preprocessing
    target_size = np.round(np.array(org_volume.shape)*spacing/target_resolution).astype('int')
    
    org_volume, extendbox = preprocessing(org_volume, LMask, spacing, target_resolution)
    
    labels = adapt_gt(annos, ids, spacing, target_resolution, extendbox)
    
    
        
        