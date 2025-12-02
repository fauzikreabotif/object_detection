# -*- coding: utf-8 -*-
"""
Created on Sun Oct 20 06:17:53 2024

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
import matplotlib.pyplot as plt

os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import extract_real_center_from_mask, get_voxel_spacing_from_mhd, do_normalization
from f_utilities import reverse_3d_grid_to_real_bboxes, reverse_3d_grid_to_real_bboxes_uncertain, convert_center_to_corners
from f_utilities import compute_iou_3d, nms_3d_optimized_GPU, froc_curve_multiple_IOUbased
import f_models_dev


def post_process_lung_mask(lung_mask, structure_size=3):
    """
    Post-process lung mask using morphological closing to fill small holes and smooth boundaries.
    
    Args:
        lung_mask (numpy array): The binary lung mask (1 for lung, 0 for background).
        structure_size (int): Size of the structuring element for closing (default=3).
        
    Returns:
        numpy array: Post-processed binary lung mask.
    """
    # Create a spherical structuring element
    struct_elem = ball(structure_size)

    # Apply morphological closing to smooth out holes and gaps
    # closed_lung_mask = binary_closing(lung_mask, structure=struct_elem)
    closed_lung_mask = binary_dilation(lung_mask, structure=struct_elem)
    closed_lung_mask = binary_fill_holes(closed_lung_mask)
    
    return closed_lung_mask


def compute_metrics(pred_boxes, true_boxes, iou_threshold=0.1):
    """
    Compute precision, recall, and F1 score for 3D bounding boxes.
    
    Args:
        pred_boxes (numpy array): Predicted bounding boxes, shape (N, 6), format [xmin, ymin, zmin, xmax, ymax, zmax].
        true_boxes (numpy array): Ground truth bounding boxes, shape (M, 6), format [xmin, ymin, zmin, xmax, ymax, zmax].
        iou_threshold (float): Intersection-over-Union (IoU) threshold to determine a match.
        
    Returns:
        precision (float): Precision metric.
        recall (float): Recall metric.
        f1_score (float): F1 score.
    """
    TP, FP, FN = 0, 0, 0  # True Positives, False Positives, False Negatives
    matched_true_boxes = []  # Keep track of which true boxes are matched

    # Convert to lists of boxes for easier iteration
    pred_boxes = pred_boxes.tolist()
    true_boxes = true_boxes.tolist()

    # Loop through predicted boxes
    for pred_box in pred_boxes:
        matched = False
        # Loop through true boxes and compute IoU
        for true_box in true_boxes:
            if true_box in matched_true_boxes:
                continue  # Skip if this true box has already been matched

            # Compute 3D IoU
            iou = compute_iou_3d(pred_box, true_box)
            if iou >= iou_threshold:
                matched = True
                matched_true_boxes.append(true_box)  # Mark this true box as matched
                break

        if matched:
            TP += 1  # True Positive: the predicted box matched a ground truth box
        else:
            FP += 1  # False Positive: predicted box had no matching ground truth box

    # Any remaining true boxes that didn't have a match are False Negatives
    FN = len(true_boxes) - len(matched_true_boxes)  # Only unmatched true boxes are FN

    # Compute precision, recall, and F1 score
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"TP: {TP}, FP: {FP}, FN: {FN}")
    return precision, recall, f1_score



os.chdir(r'D:\Repositories\yoloDet')
# os.chdir('/mnt/d/Repositories/yoloDet')



root_data = r'D:\Lung_data\lung_cad_npz_data\LungCT_1mm_180913'
root_output = r'\\192.168.10.21\home\bleeding_data_alanysis\Lung_detection\uncertainty_warm\lung-warm'
multi_scale = True
uncertain = True
# root_output = r'D:\Repositories\yoloDet\data'
voi_size = 96
half_width = int(voi_size*0.5)# // 2
# grid_size = [12, 24, 48] 
grid_size  = [12] # more deep
# grid_size  = [24, 12, 6] # for retinanet_resnet50fpn
in_value_range = [[-1000,0]]
basic_thres = 0.7


in_channel_num = n_ch = len(in_value_range)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# model = model_transformer.Model(in_channel_num).to(device)
# model = model_multiscales.Model(in_channel_num).to(device)
# model = retinanet_resnet50fpn.RetinaNet3DAnchorFree(in_channel_num).to(device)
# model = f_models_dev.annedet_RTTR3D(in_channel_num).to(device)
model = f_models_dev.Model_anedet(in_channel_num, activation = 'exp', uncertain = True).to(device)
model.load_state_dict(torch.load(join(root_output, "best_model.pth")))
model.eval()

# '''  predict on the npz trainimg'''
# root_npz = r'D:\tmp\lung_cad_npz_data'
# data_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['data'].astype(np.float32)
# data_tmp = data_tmp[:,np.newaxis,...]
# gt_tmp = np.load(join(root_npz, 'validation_data_for_3d_unet_60_w128_aug0.npz'))['label'].astype(np.uint8)
# gt_tmp = gt_tmp[:,np.newaxis,...]


#load the test list name
in_path_list = []
with open(join(root_data, r'D:\Lung_data\lung_cad_npz_data\LungCT_1mm_180913_test_LIDC_list.txt'), 'r') as fp:
    for line in fp:
        in_path_list.append(line.rstrip('\r\n'))


multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = [];  std_all =[]
for it, ids in enumerate(in_path_list):
    print(it)
    # it = 0; ids = in_path_list[it]
    org_volume = io.imread(join(root_data, ids, 'original_iso1.0.mhd'), plugin='simpleitk')
    org_mask = io.imread(join(root_data, ids, 'lung_mask_iso1.0.mhd'), plugin='simpleitk')
    org_label = io.imread(join(root_data, ids, 'answer_iso1.0.mhd'), plugin='simpleitk')
    voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'original_iso1.0.mhd'))
    
    org_mask = post_process_lung_mask(org_mask>0, structure_size=5)
    
    t = time.time()
    gt_bbx, n_labels = extract_real_center_from_mask(org_label)
    gt_bbx = np.array(gt_bbx)
    
    z, x, y = np.array(org_volume.shape)
    
    normalized_volume = np.empty([0, z, x, y])
    for nch in range(n_ch):#we add a function for multi-channel input. 
        tmp_normalized_volume = do_normalization(org_volume, in_value_range[nch])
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
    test_data = np.zeros([total_voi_num, n_ch, voi_size, voi_size, voi_size])
    start_pos_s = np.zeros([total_voi_num, 3], dtype=np.uint16)
    voi_cnt = 0

    for k in range(voi_num[0]):
        z_start = extract_org[0] + half_width * k
        for j in range(voi_num[1]):
            y_start = extract_org[1] + half_width * j
            for i in range(voi_num[2]):
                x_start = extract_org[2] + half_width * i

                test_data[voi_cnt] = normalized_volume[:,
                                     z_start:z_start + voi_size,
                                     y_start:y_start + voi_size,
                                     x_start:x_start + voi_size]
                
                start_pos_s[voi_cnt] = [z_start, y_start, x_start]

                voi_cnt += 1
    ##################################
    
    test_data = torch.from_numpy(test_data)
    
    # Initialize as empty numpy arrays
    bounding_boxes = np.empty((0, 6), dtype=np.float32)  # Shape (unknown, 6) initially
    classifications = np.empty((0,), dtype=np.float32)   # Shape (unknown,)
    std_boxes = np.empty((0, 6), dtype=np.float32)  # Shape (unknown, 6) initially
    
    for iv, (istart, patch) in enumerate(zip(start_pos_s, test_data)):
        # iv = 17; patch = test_data[iv]; istart = start_pos_s[iv]
        classification_outputs=[]; position_outputs=[]; logvarss =[]
        with torch.no_grad():
            if uncertain:
                classification_output, position_output,  logvars = model(patch.unsqueeze(0).to(device, dtype=torch.float))
            else:
                classification_output, position_output   = model(patch.unsqueeze(0).to(device, dtype=torch.float))
            
            
            for gi in range(len(grid_size)):
                classification_outputs.append(classification_output[gi][0].cpu().numpy())
                position_outputs.append(position_output[gi][0].cpu().numpy())
                if uncertain:
                    logvarss.append(logvars[gi][0].cpu().numpy())

        # Get real bounding boxes and confidences
        real_bbx_hasil = []; confi_hasil = []; std_hasil = []
        for i_s, iscale in enumerate(grid_size):
            # i_s = 0; iscale = grid_size[i_s]
            if not np.max(classification_outputs[i_s])>basic_thres:
                continue
            # print(iv)
            if uncertain:
                real_bbx_hasi, confi_hasi, std_hasi = reverse_3d_grid_to_real_bboxes_uncertain(
                    position_outputs[i_s], classification_outputs[i_s], logvarss[i_s], grid_size=iscale, mask_shape=(96, 96, 96)
                )
                std_hasil+=std_hasi 
            else:
                real_bbx_hasi, confi_hasi = reverse_3d_grid_to_real_bboxes(
                    position_outputs[i_s], classification_outputs[i_s], grid_size=iscale, mask_shape=(96, 96, 96)
                )
            real_bbx_hasil+=real_bbx_hasi; confi_hasil+=confi_hasi
            
        
        if len(confi_hasil) == 0:
            continue
        
        
        if uncertain:
            std_hasil = np.array(std_hasil)[np.array(confi_hasil) > basic_thres]
            std_boxes = np.concatenate([std_boxes, std_hasil], axis=0)
        # Convert to numpy arrays and filter by confidence > 0.5
        real_bbx_hasil = np.array(real_bbx_hasil)[np.array(confi_hasil) > basic_thres]
        confi_hasil = np.array(confi_hasil)[np.array(confi_hasil) > basic_thres]
        
        real_bbx_hasil[:,:3] = real_bbx_hasil[:,:3]+istart# add with the start potition to get the potition in original input 
        # Concatenate the results to the existing arrays
        
        bounding_boxes = np.concatenate([bounding_boxes, real_bbx_hasil], axis=0)
        classifications = np.concatenate([classifications, confi_hasil], axis=0)
    
    ss = []
    for ik, bbi in  enumerate(bounding_boxes):
        zz = z-1 if int(bbi[0])>z-1 else int(bbi[0])
        xx = x-1 if int(bbi[1])>x-1 else int(bbi[1])
        yy = y-1 if int(bbi[2])>y-1 else int(bbi[2])
        if org_mask[zz, xx, yy] == 1:
            ss.append(ik)
    ss = np.array(ss)
    
    classifications = classifications[ss]
    bounding_boxes = bounding_boxes[ss]
    std_boxes = std_boxes[ss]
    
    multi_classifications.append(classifications)
    multi_bboxes.append(bounding_boxes)
    multi_gt_bboxes.append(gt_bbx)
    times.append(time.time()-t)
    if uncertain:
        std_all.append(std_boxes)
    
np.savez(join(root_output, 'test_arealung_dilfill_07_center.npz'), confidences = multi_classifications, bbox = multi_bboxes, gt = multi_gt_bboxes, uncertainty = std_all, time = times)
    
    
# === NMS - FROC calculation =====
# ==========================
dataload = np.load(join(root_output, 'test_arealung_dilfill_07_center.npz'),  allow_pickle=True)  
confs =  dataload['confidences']; bboxes =  dataload['bbox']; stds =  dataload['uncertainty']; gts = dataload['gt']; 
multi_confs = []; multi_bboxes=[]; multi_gt_bboxes=[]
for i_ in range(len(confs)):
    # i_ = 0
    print(i_)
    conf = confs[i_]; bbx = bboxes[i_]; std = stds[i_]; gt = gts[i_]
    std = np.mean(np.exp(0.5 * std), axis=1)  # Convert log variance to std deviation

    keep = (std < 0.09) & (conf > 0.9)
    # keep = conf > 0.9
    std = std[keep]; conf = conf[keep]; bbx = bbx[keep]
    
    keep = nms_3d_optimized_GPU(torch.tensor(bbx).to(device), torch.tensor(conf).to(device), iou_threshold=0.1).cpu().numpy()
    std = std[keep]; conf = conf[keep]; bbx = bbx[keep]
    
    bbx_corner = np.array([convert_center_to_corners(bbox) for bbox in bbx])
    gt_corner = np.array([convert_center_to_corners(bbox) for bbox in gt])
    

    multi_confs.append(conf)
    multi_bboxes.append(bbx_corner)
    multi_gt_bboxes.append(gt_corner)
    
all_froc_thresholds_, sensitivity_, false_positive_rate_ = froc_curve_multiple_IOUbased(multi_bboxes, multi_confs, multi_gt_bboxes, iou_threshold=0.1)    
    
 
plt.figure(figsize=(8, 6))
plt.plot(false_positive_rate[:1500], sensitivity[:1500],  linestyle='-', color='b', label='FROC Curve')
plt.plot(false_positive_rate_[:1500], sensitivity_[:1500],  linestyle='-', color='r', label='FROC Curve')
# Label the axes
plt.xlabel('False Positives per Case', fontsize=12)
plt.ylabel('Sensitivity (True Positive Rate)', fontsize=12)
plt.title('FROC Curve', fontsize=14)

# plt.ylim(0,1)
plt.yticks(np.arange(0, 1, 0.1))
# plt.xlim(0,100)
# plt.xticks(np.arange(0, 25, 5))
# Display grid and legend
plt.grid(True)
plt.legend(['without', 'with uncertainty'])
plt.show()
      
    
    
# -->>>   old-version
    
    keep = nms_3d_optimized_GPU(list(bounding_boxes), list(classifications), iou_threshold=0.1)
    
    classifications = classifications[keep]
    bounding_boxes = bounding_boxes[keep]
    #eliminate outside lung area 
    # ss = np.array([i for i, bbi in  enumerate(bounding_boxes) if org_mask[int(bbi[0]), int(bbi[1]), int(bbi[2])] == 1])
    ss = []
    for ik, bbi in  enumerate(bounding_boxes):
        zz = z-1 if int(bbi[0])>z-1 else int(bbi[0])
        xx = x-1 if int(bbi[1])>x-1 else int(bbi[1])
        yy = y-1 if int(bbi[2])>y-1 else int(bbi[2])
        if org_mask[zz, xx, yy] == 1:
            ss.append(ik)
    ss = np.array(ss)
    
    
    classifications = classifications[ss]
    bounding_boxes = bounding_boxes[ss]
    
    
    bounding_boxes_corner = np.array([convert_center_to_corners(bbox) for bbox in bounding_boxes])
    gt_bbx_corner = np.array([convert_center_to_corners(bbox) for bbox in gt_bbx])
    
    _,_,_=compute_metrics(bounding_boxes_corner, gt_bbx_corner, iou_threshold=0.1)
    
    # mask, gbbx = downsample_mask_and_bboxes(org_label, bounding_boxes_corner, downsample_factor=2)
    # ori_im, _ = downsample_mask_and_bboxes(normalized_volume[0], gt_bbx_corner, downsample_factor=2)
    # visualize_mask_and_bboxes(ori_im, mask>0, gbbx, xyz=True)
    # compute_iou_3d(gt_bbx_corner[0], bounding_boxes_corner[1])
    
    multi_classifications.append(classifications)
    multi_bboxes.append(bounding_boxes_corner)
    multi_gt_bboxes.append(gt_bbx_corner)
    
    times.append(time.time()-t)
np.savez(join(root_output, 'test_arealung_dilfill.npz'), confidences = multi_classifications, bbox = multi_bboxes, gt = multi_gt_bboxes, time = times)

all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_multiple_IOUbased(multi_bboxes, multi_classifications, multi_gt_bboxes, iou_threshold=0.1)    
    
    
plt.figure(figsize=(8, 6))

# Plot the FROC curve: Sensitivity vs False Positive Rate
# plt.plot(false_positive_rate_, sensitivity_,  linestyle='-', color='r', label='FROC Curve')
plt.plot(false_positive_rate[:1500], sensitivity[:1500],  linestyle='-', color='b', label='FROC Curve')
# Label the axes
plt.xlabel('False Positives per Case', fontsize=12)
plt.ylabel('Sensitivity (True Positive Rate)', fontsize=12)
plt.title('FROC Curve', fontsize=14)

# plt.ylim(0,1)
plt.yticks(np.arange(0, 1, 0.1))
# plt.xlim(0,100)
# plt.xticks(np.arange(0, 25, 5))
# Display grid and legend
plt.grid(True)
plt.legend(['only on lung - modlR'])
plt.show()
    
    
    
# cc = np.load(r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\new_label_data\n_postitive_c05p5_sgd_aug4_e100_5075\test_arealung_dilfill.npz', allow_pickle = True)
# multi_classifications_ = cc['confidences']   ;  multi_bboxes_ = cc['bbox'] ; multi_gt_bboxes_ = cc['gt']
 
# all_froc_thresholds_, sensitivity_, false_positive_rate_ = froc_curve_multiple(multi_bboxes_, multi_classifications_, multi_gt_bboxes_, iou_threshold=0.1)    
       

# plt.figure(figsize=(8, 6))

# # Plot the FROC curve: Sensitivity vs False Positive Rate
# plt.plot(false_positive_rate_[:1500], sensitivity_[:1500],  linestyle='-', color='r', label='FROC Curve')
# plt.plot(false_positive_rate[:1500], sensitivity[:1500],  linestyle='-', color='b', label='FROC Curve')
# # Label the axes
# plt.xlabel('False Positives per Case', fontsize=12)
# plt.ylabel('Sensitivity (True Positive Rate)', fontsize=12)
# plt.title('FROC Curve', fontsize=14)

# # plt.ylim(0,1)
# plt.yticks(np.arange(0, 1, 0.1))
# # plt.xlim(0,100)
# # plt.xticks(np.arange(0, 25, 5))
# # Display grid and legend
# plt.grid(True)
# plt.legend(['positive', 'mix'])
# plt.show()   
    
    
    
    
    
    
    












