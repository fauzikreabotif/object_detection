# -*- coding: utf-8 -*-
"""
Created on Wed Dec 25 16:00:37 2024

@author: rizki
"""


import os, csv
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
addr = r'D:\Bleeding_Experiments\UnetsharpDS1L1_SS_MO\v3_nonFP'
# addr = r'D:\Bleeding_Experiments\UnetsharpDS1L1_SS_MO\v3\fold_6'

step_num = 0.1
list_froc = [os.path.join(root, j) for root, dirs, files in os.walk(addr) for j in files if 'froc' in j]
max_fps = 0
src_fps = []
src_sensitivity = []
out_data = []

for i in range(len(list_froc)):
    data = pd.read_csv(list_froc[i], header=None, index_col=False, usecols=[0,1], skiprows=3, skipfooter=3, engine='python').values.tolist()

    fps_num = data[len(data)-1][0]
    if(fps_num > max_fps):
        max_fps = fps_num
    
    src_fps.append([r[0] for r in data])
    src_sensitivity.append([r[1] for r in data])

dst_fps = np.arange(0, max_fps + step_num, step_num)
out_data.append(list(dst_fps))

for i in range(len(list_froc)):
    dst_sensitivity = np.interp(dst_fps, src_fps[i], src_sensitivity[i])
    out_data.append(list(dst_sensitivity))


dst_fps_test = dst_fps.copy()
outdata = np.array(out_data[1:])
avr_ = np.average(outdata, axis = 0)
arr_ = np.std(outdata, axis = 0)

dst_fps_val1 = dst_fps.copy()
outdata_val = np.array(out_data[1:])
avr_v1 = np.average(outdata_val, axis = 0)
arr_v1 = np.std(outdata_val, axis = 0)








#load the test list name
in_path_list = []
with open('D:\Bleeding_DATA\split_withouthead\group_3.txt', 'r') as fp:
    for line in fp:
        in_path_list.append(line.rstrip('\r\n'))


multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
gt_masks_all = []; gt_radii_all = []
for it, ids in enumerate(in_path_list):
# for it in range(9,12):
    print(it)
    # it = 0; ids = in_path_list[it]
    org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
    org_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
    org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
    voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'ori.mhd'))
    
    gt_masks, gt_radii = create_gt_masks_for_case(org_label)
    
    gt_masks_all.append(gt_masks)
    gt_radii_all.append(gt_radii)


cc = np.load(r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\real_bleeding_experiments\anedet\test3\last_test.npz', allow_pickle = True)
multi_classifications_ = cc['confidences']   ;  multi_bboxes_ = cc['bbox'] ; multi_gt_bboxes_ = cc['gt']
all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_custom_gpu(multi_bboxes_, multi_classifications_, gt_masks_all, gt_radii_all)

cc = np.load(r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\real_bleeding_experiments\anedet_transformer\test1\last_test.npz', allow_pickle = True)
multi_classifications_ = cc['confidences']   ;  multi_bboxes_ = cc['bbox'] ; multi_gt_bboxes_ = cc['gt']
all_froc_thresholds_1, sensitivity_1, false_positive_rate_1 = froc_curve_custom_gpu(multi_bboxes_, multi_classifications_, gt_masks_all, gt_radii_all)



bboxes_list=multi_bboxes_; confidences_list= multi_classifications_; gt_mask_list=gt_masks_all;  radii_list=gt_radii_all


plt.figure(figsize=(8, 6))

# Plot the FROC curve: Sensitivity vs False Positive Rate

# plt.plot(false_positive_rate, sensitivity*100,  linestyle='-', color='b', label='FROC Curve')
plt.plot(false_positive_rate_1, sensitivity_1*100,  linestyle='-', color='c', label='FROC Curve')

# plt.plot(dst_fps_test, avr_,  linestyle='-', color='r', label='FROC Curve')
# plt.plot(dst_fps_val1, avr_v1,  linestyle='-', color='m', label='FROC Curve')



# Label the axes
plt.xlabel('False Positives per Case', fontsize=12)
plt.ylabel('Sensitivity (True Positive Rate)', fontsize=12)
plt.title('FROC Curve', fontsize=14)

# plt.ylim(0,1)
plt.yticks(np.arange(0, 110, 10))
# plt.xlim(0,700)
# plt.xticks(np.arange(0, 25, 5))
# Display grid and legend
plt.grid(True)
plt.legend([ 'Yolo-base',' Yolo-base with Multi-headAtt.','U-Net#', 'U-Net# with FP reduction',])
plt.show() 



# ==========================================
data_npz = 'D:\Bleeding_DATA\split_withouthead'
addr = r'\\192.168.10.21\home\bleeding_data_alanysis\yolobased\real_bleeding_experiments\anedet_losspriority'
root_data = r'D:\Bleeding_DATA\withouthead'

step_num = 0.1
max_fps = 0
src_fps = []
src_sensitivity = []
out_data = []
dats = range(1,4)
for i in dats:
    data_npz_i = join(data_npz, 'group_'+str(i)+'.txt')
    in_path_list = []
    with open(data_npz_i, 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))


    multi_classifications = []; multi_bboxes = []; multi_gt_bboxes = []; times = []
    gt_masks_all = []; gt_radii_all = []
    for it, ids in enumerate(in_path_list):
    # for it in range(9,12):
        print(it)
        # it = 0; ids = in_path_list[it]
        org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        org_mask = io.imread(join(root_data, ids, 'body_mask.mhd'), plugin='simpleitk')
        org_label = io.imread(join(root_data, ids, 'gt.mhd'), plugin='simpleitk')
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data, ids, 'ori.mhd'))
        
        gt_masks, gt_radii = create_gt_masks_for_case(org_label)
        
        gt_masks_all.append(gt_masks)
        gt_radii_all.append(gt_radii)
    
    path_i = join(addr, 'test'+str(i), 'last_test.npz')
    cc = np.load(path_i , allow_pickle = True)
    multi_classifications_ = cc['confidences']   ;  multi_bboxes_ = cc['bbox'] ; multi_gt_bboxes_ = cc['gt']
    all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_custom_gpu(multi_bboxes_, multi_classifications_, gt_masks_all, gt_radii_all)
    print(np.max(sensitivity))
    fps_num = false_positive_rate[-1]
    if(fps_num > max_fps):
        max_fps = fps_num
    
    src_fps.append(false_positive_rate)
    src_sensitivity.append(sensitivity)

dst_fps = np.arange(0, max_fps + step_num, step_num)
out_data.append(list(dst_fps))

for i in range(len(dats)):
    dst_sensitivity = np.interp(dst_fps, src_fps[i], src_sensitivity[i])
    out_data.append(list(dst_sensitivity))


dst_fps_test = dst_fps.copy()
outdata = np.array(out_data[1:])
avr_ = np.average(outdata, axis = 0)
arr_ = np.std(outdata, axis = 0)

dst_fps_test_1 = dst_fps.copy()
outdata = np.array(out_data[1:])
avr_1 = np.average(outdata, axis = 0)
arr_1 = np.std(outdata, axis = 0)


ranges = range(750,3000)
fig, ax = plt.subplots(1)

ax.plot(dst_fps_test, avr_, 'r-')
# ax.fill_between(dst_fps_test, avr_-arr_, avr_+arr_, lw=2, color='red', alpha=0.1)
# ax.plot(dst_fps_test_1[:7000], avr_1[:7000], 'b-')
# ax.fill_between(dst_fps_test_1, avr_1-arr_1, avr_1+arr_1, lw=2, color='b', alpha=0.1)
# ax.set_title("Mean FROC curves- new dataset", weight="bold", fontsize=15)
ax.set_xlabel('Number of false positives [/case]', fontsize=12)
ax.set_ylabel('Sensitivity [%]', fontsize=12)
# plt.yticks(np.arange(0, 110, 10))
# plt.xticks(np.arange(0, 800, 100))
# plt.ylim([0, 100])
# plt.xlim([0, 1250])
# ax.legend(['test_+CNN', 'test_+CNN_std', 'test', 'test_std'],loc="lower right")
# ax.legend(['UNet', '_nolegend_', 'FRRN', '_nolegend_', 'Unet++', '_nolegend_', 'att_UNet++', '_nolegend_', 'HbUNet', '_nolegend_'],loc="lower right")
ax.legend([ 'Bleeding detection'],loc="lower right")
ax.grid()
fig.set_dpi(160)
plt.show()

