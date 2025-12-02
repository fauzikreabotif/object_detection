# -*- coding: utf-8 -*-
"""
Created on Mon Sep  1 13:47:45 2025

@author: rizki
"""

import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from skimage import io
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from os.path import join
import pickle
import json
from skimage.transform import resize
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import DBSCAN
from scipy.ndimage import zoom
import time
os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import convert_center_to_corners, do_normalization, remove_small_boxes, auto_tune_eps, remove_n_merge_fp_with_dbscan_v2
from f_utilities import get_voxel_spacing_from_mhd, rescale_box_center_size, resize_ct_and_boxes_to_target, visualize_labels_and_bboxes_without_original, nms_3d_optimized_GPU
from f_evaluation import  classify_predictions_vs_gt, froc_curve_box_custom_gpu_v2

class ResidualBlock(nn.Module):

    def __init__(self, in_channels, out_channels, is_first_resblock=False):
        super(ResidualBlock, self).__init__()
        self.is_ch_changed = (in_channels != out_channels)

        if self.is_ch_changed:
            if is_first_resblock:
                stride = 1
            else:
                stride = 2
            self.shortcut = nn.Conv3d(in_channels, out_channels, 1, stride=stride)
        else:
            stride = 1

        self.bn1 = nn.BatchNorm3d(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1,
                               stride=stride)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1,
                               stride=1)

    def forward(self, x):
        shortcut = x
        out = self.bn1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.conv2(out)

        if self.is_ch_changed:
            shortcut = self.shortcut(x)

        out += shortcut
        return out


class ResNet18(nn.Module):

    def __init__(self, in_channels=1, out_channels=2):

        super(ResNet18, self).__init__()

        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.res_block1 = ResidualBlock(64, 64)
        self.res_block2 = ResidualBlock(64, 64)
        
        self.res_block3 = ResidualBlock(64, 128)
        self.res_block4 = ResidualBlock(128, 128)

        self.res_block5 = ResidualBlock(128, 256)
        self.res_block6 = ResidualBlock(256, 256)

        self.res_block7 = ResidualBlock(256, 512)
        self.res_block8 = ResidualBlock(512, 512)

        self.avg_pool = nn.AdaptiveAvgPool3d((1,1,1))
        self.fc = nn.Linear(512, out_channels)
        self.drop_out_fc = nn.Dropout(0.5)


    def forward(self, x):

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.maxpool(out)
        
        out = self.res_block1(out)
        out = self.res_block2(out)
        out = self.res_block3(out)
        out = self.res_block4(out)
        out = self.res_block5(out)
        out = self.res_block6(out)
        out = self.res_block7(out)
        out = self.res_block8(out)        
        
        out = self.avg_pool(out)
        out = out.view(out.size(0), -1)
        out = self.drop_out_fc(out)
        out = self.fc(out)
        
        # out = F.softmax(out, dim=1)

        return out
  

def extract_patch(Y, center, patch_size=(10, 10, 10), pad_value = -1000):
    """
    Extract a 3D patch from volume Y with zero padding if patch goes outside.
    
    Args:
        Y (ndarray): 3D array, shape (D, H, W)
        center (tuple): (z, y, x) center of the patch
        patch_size (tuple): (d, h, w) size of the patch
    
    Returns:
        patch (ndarray): extracted patch of shape patch_size
    """
    D, H, W = Y.shape
    d, h, w = patch_size
    cz, cy, cx = center
    
    # half sizes
    dz, hy, wx = d // 2, h // 2, w // 2
    
    # output patch initialized with zeros
    patch = np.ones((d, h, w), dtype=Y.dtype)*pad_value
    
    # ranges in original volume
    zmin, zmax = cz - dz, cz + dz
    ymin, ymax = cy - hy, cy + hy
    xmin, xmax = cx - wx, cx + wx
    
    # clip ranges to stay inside Y
    zmin_src, zmax_src = max(zmin, 0), min(zmax, D)
    ymin_src, ymax_src = max(ymin, 0), min(ymax, H)
    xmin_src, xmax_src = max(xmin, 0), min(xmax, W)
    
    # destination indices in patch
    zmin_dst, zmax_dst = zmin_src - zmin, zmax_src - zmin
    ymin_dst, ymax_dst = ymin_src - ymin, ymax_src - ymin
    xmin_dst, xmax_dst = xmin_src - xmin, xmax_src - xmin
    
    # copy overlap
    patch[zmin_dst:zmax_dst, ymin_dst:ymax_dst, xmin_dst:xmax_dst] = \
        Y[zmin_src:zmax_src, ymin_src:ymax_src, xmin_src:xmax_src]
    
    return patch


def extract_patch_from_originalbox(Y, bbx_center , out_size=(32, 32, 32), pad_value=-1000):
    """
    Extract a 3D VOI from volume Y with given center and bbox size,
    then resize it to a fixed output size.

    Args:
        Y (ndarray): 3D array, shape (D, H, W)
        center (tuple): (z, y, x) center of the patch
        bbox_size (tuple): (d, h, w) physical size of the cropped VOI
        out_size (tuple): final resized size (dz, dy, dx)
        pad_value (int/float): value used for padding outside volume

    Returns:
        patch (ndarray): extracted & resized patch of shape out_size
    """
    D, H, W = Y.shape
    cz, cy, cx, d, h, w = bbx_center

    # half sizes
    dz, hy, wx = d // 2, h // 2, w // 2

    # output patch initialized with pad_value
    patch = np.ones((d, h, w), dtype=Y.dtype) * pad_value

    # ranges in original volume
    zmin, zmax = cz - dz, cz + dz
    ymin, ymax = cy - hy, cy + hy
    xmin, xmax = cx - wx, cx + wx

    # clip ranges to stay inside Y
    zmin_src, zmax_src = max(zmin, 0), min(zmax, D)
    ymin_src, ymax_src = max(ymin, 0), min(ymax, H)
    xmin_src, xmax_src = max(xmin, 0), min(xmax, W)

    # destination indices in patch
    zmin_dst, zmax_dst = zmin_src - zmin, zmax_src - zmin
    ymin_dst, ymax_dst = ymin_src - ymin, ymax_src - ymin
    xmin_dst, xmax_dst = xmin_src - xmin, xmax_src - xmin

    # copy overlap from source to patch
    patch[zmin_dst:zmax_dst, ymin_dst:ymax_dst, xmin_dst:xmax_dst] = \
        Y[zmin_src:zmax_src, ymin_src:ymax_src, xmin_src:xmax_src]

    # resize patch to fixed out_size
    zoom_factors = [out_size[0] / patch.shape[0],
                    out_size[1] / patch.shape[1],
                    out_size[2] / patch.shape[2]]
    patch_resized = zoom(patch, zoom_factors, order=1)  # order=1 = trilinear interpolation

    return patch_resized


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



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

root_data = r'D:\Fracture_dataset\PENGWIN'
root_model = r'\\192.168.10.21\home\Fracture_experiment\revisi_thesis\iso125'
root_group = r'D:\Fracture_dataset\PENGWIN\npz_V2\group_list'

folds = [1,2,3,4,5]
train_list = [[], [3,4,5,6,7,8,9], [1,5,6,7,8,9,10], [1,2,3,7,8,9,10], [1,2,3,4,5,9,10], [1,2,3,4,5,6,7]]
val_list = [[], [10], [2], [4], [6], [8]]
test_list = [[], [1,2], [3,4], [5,6], [7,8], [9,10]]
mode_ = 'test'
if mode_ == 'test':
    glist = test_list 
elif mode_ == 'val': 
    glist = val_list
else:   
    glist = train_list
    
mark = f'last_shift80_voipad_0.7_{mode_}_withoutnms.pkl'
iso_voxspace = 1.25 # in the revision, we use iso_voxspace and 5 folds
resize_image = 1.0

voitpfpsize = 64
in_value_range =  [1,1800]; out_value_range = [0,1]

times = []; src_fps = []; src_sensitivity = []; max_fps = 0
for fi in  folds:
    print(f'==================  fold-{fi}  ==================')
    TPFPmodel_path = join(root_model, f'test{fi}', 'classification', 'model_100epoch.pth')
    model_tpfp = ResNet18(1,1).to(device)
    model_tpfp.load_state_dict(torch.load(TPFPmodel_path))
    model_tpfp.eval()
    
    #load the test list name
    in_path_list = []
    for g in glist[fi]:
        with open(join(root_group, f'group{fi}.txt'), 'r') as fp:
            for line in fp:
                in_path_list.append(line.rstrip('\r\n'))
                
    path_i = join(root_model, f'test{fi}', mark)
    with open(path_i, 'rb') as f:
        cc = pickle.load(f)
    multi_classifications_ = [np.array(i).astype(np.float16) for i in cc['confidences']]
    multi_bboxes_ = [np.array(i).astype(np.float16) for i in cc['bbox']]
    multi_gt_bboxes_ = [np.array(i).astype(np.float16) for i in  cc['gt']]
    
    multi_classifications = []; multi_bboxes_cor = []; multi_bboxes_cen = [];
    for it, ids in enumerate(in_path_list):
    # for it in range(9,12):
        print(it)
        # it = 0; ids = in_path_list[it]
        org_volume = io.imread(join(root_data,'train_images', ids + '.mha'), plugin='simpleitk')
        body_mask = np.load(join(root_data,'train_bodymask',  ids+'_body_mask_n_time.npz'))['body_mask']
        #load GT
        gt_bbx = load_jsonnya(join(root_data, 'train_boxes', ids + '.json')); gt_bbx_ori = gt_bbx.copy()
        #revisi: iso : 1.25
        shp = np.array(org_volume.shape)
        voxel_spacing = get_voxel_spacing_from_mhd(join(root_data,'train_images', ids + '.mha')) #[x,y,z]
        voxel_spacing = np.roll(voxel_spacing, 1); #x,y,z --> z,x,y
        shp = np.array([int(np.round(voxel_spacing[0]*shp[0]/iso_voxspace)), int(np.round(voxel_spacing[1]*shp[1]/iso_voxspace)), int(np.round(voxel_spacing[2]*shp[2]/iso_voxspace))]) # target voxel_spacing[0],  #x,y,z --> z,x,y
        
        z, x, y = shp
        org_volume, gt_bbx =  resize_ct_and_boxes_to_target(org_volume, gt_bbx, target_shape = (z, x, y))
        body_mask = resize(body_mask,  (z, x, y), order=1, mode='edge', anti_aliasing=True, preserve_range=True)
        body_mask = np.round(body_mask)
        gt_bbx = np.array(gt_bbx)
        
        
        t = time.time()
        
        s = multi_classifications_[it]>0.9
        p_classifications = multi_classifications_[it][s]
        p_bboxes = multi_bboxes_[it][s]
        
        p_bboxes, p_classifications = remove_small_boxes(p_bboxes, p_classifications, min_size=5)
        # multi organ removal & body
        ss = []
        for ik, bbi in  enumerate(p_bboxes):
            bbi = np.round(bbi).astype(np.int32)
            zz, xx, yy = bbi[:3]
            try:
                if body_mask[zz, xx, yy] == 1:
            # if org_mask[zz, xx, yy] == 1 and multi_mask[zz, xx, yy] == 0  :
                    ss.append(ik)
            except: #if outside of the image
                continue
        ss = np.array(ss)
        confident = p_classifications[ss]
        bbx_center = p_bboxes[ss]
        
        # eps_estimate = auto_tune_eps(bbx_center, k=2, percentile=10)
        # # eps_estimate = 3
        # print("Estimated eps:", eps_estimate)
        # bbx_center, confident = remove_n_merge_fp_with_dbscan_v2(bbx_center, confident, eps=eps_estimate, min_samples=2, merge_mode='outer') 
        #======= calculate mns
        
        bounding_boxes_gpu = torch.tensor(bbx_center, dtype=torch.float32).cuda().to(device)
        classifications_gpu = torch.tensor(confident, dtype=torch.float32).cuda().to(device)
        keep = nms_3d_optimized_GPU(bounding_boxes_gpu, classifications_gpu, iou_threshold=0.1)
        keep = keep.cpu().numpy()
        bbx_center = bbx_center[keep]
        confident  = confident[keep]
    
        #==== TPFP reduce   ===========
        norm_data = do_normalization(org_volume, in_value_range, out_value_range)
        # bbb = rescale_box_center_size(bbx_center, init_size , org_volume.shape)
        bbb = bbx_center.copy()
        
        dims = np.ones((len(confident), 3))*voitpfpsize
        bbb[:, 3:] =  dims
        bbb = np.int16(np.round(bbb))
        
        new_prob = []
        for ib, bb  in  enumerate(bbb):
            voi = extract_patch(norm_data, bb[:3], patch_size=(voitpfpsize, voitpfpsize, voitpfpsize), 
                                pad_value = np.min(out_value_range))
            voi = voi[np.newaxis,np.newaxis,:,:,:]
            voi = torch.tensor(voi,dtype=torch.float32).cuda().to(device)
            with torch.no_grad():
                outputs = model_tpfp(voi)                    # logits
                probs = torch.sigmoid(outputs)
                prob_class = probs.cpu().detach().numpy()[0]
                # probs = torch.softmax(outputs, dim=1)    # probabilities
                # prob_class = probs[:, 1].cpu().detach().numpy()  # probs[:, 1] --> class=1 probability || probs[:, 0] --> class=0 probability
                new_prob.append(prob_class[0])
        
        new_prob = np.array(new_prob)
        selectfp = new_prob>0.5
        # confident = new_prob.copy()
        confident = confident[selectfp]
        bbx_center = bbx_center[selectfp,:]
        
    
             
            
        # bbx_center, confident = remove_n_merge_fp_with_dbscan_v2(p_bboxes, p_classifications, eps=3.0, min_samples=2, merge_mode='average') 
        
        
        bounding_boxes_corner = np.array([convert_center_to_corners(bbox) for bbox in bbx_center])
        multi_bboxes_cen.append(bbx_center)
        multi_bboxes_cor.append(bounding_boxes_corner)
        multi_classifications.append(confident)
        
        
        
        # ===== showing 
        # s = confident>0.9
        # pbbx= bounding_boxes_corner[s]
        # pconf = confident[s]
        
        # ignored_multiboxes = True
        # label_pred = classify_predictions_vs_gt([pbbx], [pconf], [multi_gt_bboxes_[it]], 
        #                                 mode='center', iou_threshold=0.1, ignored_multiboxes=ignored_multiboxes)
    
        # # org_volume = io.imread(join(root_data, ids, 'ori.mhd'), plugin='simpleitk')
        # normalized_volume = do_normalization(org_volume, [-100, 200])
        
        # # gt_bx =  gt_bbx.astype(np.uint16)
        
        # for si in range(1, z , 2):
        #     # visualize_predictions_with_confidence(normalized_volume, pbbx, pconf, multi_gt_bboxes_[it], si)
            
        #     visualize_predictions_with_labels(normalized_volume, pbbx, pconf, gt_bbx, label_pred[0], si)
       
        
        # for bi in gt_bbx:
        #     for si in range(bi[0], bi[3],5):
        #         visualize_predictions_with_confidence(normalized_volume, pbbx, pconf, gt_bbx, si)
        
        # # cc, ss, ff = froc_curve_custom_gpu([bounding_boxes_corner], [confident], [gt_masks], [gt_radii])
        # print(f'sensitiv: {np.max(ss)} - FP {np.max(ff)}')
        # nfp = calculate_fp_due_to_multiple_tp([bounding_boxes_corner], [confident], [gt_masks], [gt_radii])
        # print(nfp)
        times.append(time.time()-t)
    # calculate_fp_due_to_multiple_tp(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
    ignored_multiboxes = True
    all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_box_custom_gpu_v2(multi_bboxes_cor, 
                                                                                         multi_classifications, 
                                                                                         multi_gt_bboxes_, 
                                                                                         mode='center',  
                                                                                         ignored_multiboxes=ignored_multiboxes)
    
    # np.mean(np.array(times)+np.array(times_body)+np.array(multi_time_))
    # all_froc_thresholds, sensitivity, false_positive_rate = froc_curve_custom_gpu_ignoringFPonTP(multi_bboxes_cor, multi_classifications, gt_masks_all, gt_radii_all)
    plt.plot(false_positive_rate, sensitivity*100)
    plt.yticks(np.arange(0, 110, 10))
    plt.xlabel('Number of false positives [/case]', fontsize=12)
    plt.ylabel('Sensitivity [%]', fontsize=12)
    # plt.xticks(np.arange(0, 10, 1))
    plt.grid()
    plt.ylim(0,100)
    # plt.xlim(0,9)
    plt.pause(0.1)
    
    sen_ = sensitivity.copy()
    fls_ = false_positive_rate.copy()
    
    fig, ax = plt.subplots(1)
    ax.plot(fls_, sen_*100, 'k-')
    ax.plot(fls_db, sen_db*100, 'b-')
    ax.plot(fls_cnn, sen_cnn*100, 'r-')
    ax.plot(fls_full, sen_full*100, 'g-')
    ax.set_xlabel('Number of false positives [/case]', fontsize=12)
    ax.set_ylabel('Sensitivity [%]', fontsize=12)
    ax.legend([ '3D OD ','3D OD + DBSCAN', '3D OD + CNN', '3D OD + DBSCAN + CNN', '3pair, 10percentile', '4pair, 10percentile'],loc="lower right")
    plt.yticks(np.arange(0, 110, 10))
    # plt.xticks(np.arange(0, 40, 5))
    plt.ylim(0,100)
    plt.xlim(0,23)
    ax.grid()
    fig.set_dpi(160)
    plt.show()
    
    




import imageio.v2 as imageio
#import imageio
import json
import matplotlib.pyplot as plt
import napari
import numpy as np


def generate_napari_bbox_data(box):

    all_points = []
    all_vectors = []

    # b = box['bbox']
    b=box.copy()
    # 8 corner points: (z, y, x)
    corners = np.array([
                 [b[0], b[1], b[2]],  # 0
                 [b[0], b[1], b[5]],  # 1
                 [b[0], b[4], b[2]],  # 2
                 [b[0], b[4], b[5]],  # 3
                 [b[3], b[1], b[2]],  # 4
                 [b[3], b[1], b[5]],  # 5
                 [b[3], b[4], b[2]],  # 6
                 [b[3], b[4], b[5]],  # 7
              ])
    
    all_points.extend(corners)

    # 12 edges (start_index, end_index)
    edges = [ (0, 1), (0, 2), (1, 3), (2, 3),  # bottom face
              (4, 5), (4, 6), (5, 7), (6, 7),  # top face
              (0, 4), (1, 5), (2, 6), (3, 7)]  # vertical edges

    for start, end in edges:
        start_pt = corners[start]
        vec = corners[end] - corners[start]
        all_vectors.append([start_pt, vec])

    return np.array(all_points), np.array(all_vectors)


def check_bounding_box(org_label, GT_boxs, TP_boxs, FP_boxs): 
    cmap = plt.get_cmap('tab20')  # 20色以上のカラーマップが良い
    label_colors = {
        i: cmap(i % 20)[:3]  # RGB, 0〜1
        for i in np.unique(org_label) if i != 0  # ラベル0（背景）は除く
    }
    
    viewer = napari.Viewer(ndisplay=3)
    viewer.add_labels(org_label, name='Labels', opacity=0.7)
    
    cnt = 1
    for bounding_box in GT_boxs:
           point, vector = generate_napari_bbox_data(bounding_box)

           corner_name = f"BoxCorners{str(cnt)}"
           edge_name = f"BoxEdges{str(cnt)}"

           viewer.add_points(point, size=2, face_color='yellow', name=corner_name)
           viewer.add_vectors(vector, edge_color='yellow', edge_width=2, name=edge_name)
          
           cnt += 1

    print(cnt-1)
    
    cnt = 1
    for bounding_box in TP_boxs:
           point, vector = generate_napari_bbox_data(bounding_box)

           corner_name = f"BoxCorners{str(cnt)}"
           edge_name = f"BoxEdges{str(cnt)}"

           viewer.add_points(point, size=2, face_color='cyan', name=corner_name)
           viewer.add_vectors(vector, edge_color='cyan', edge_width=2, name=edge_name)
          
           cnt += 1

    print(cnt-1)
    
    cnt = 1
    for bounding_box in FP_boxs:
           point, vector = generate_napari_bbox_data(bounding_box)

           corner_name = f"BoxCorners{str(cnt)}"
           edge_name = f"BoxEdges{str(cnt)}"

           viewer.add_points(point, size=2, face_color='red', name=corner_name)
           viewer.add_vectors(vector, edge_color='red', edge_width=2, name=edge_name)
          
           cnt += 1

    print(cnt-1)
    
    
    napari.run()


ignored_multiboxes = True
label_pred = classify_predictions_vs_gt([bounding_boxes_corner], [confident], [gt_bbx], 
                                mode='center', iou_threshold=0.1, ignored_multiboxes=ignored_multiboxes)  

org_label =  io.imread(join(root_data,'train_labels', ids + '.mha'), plugin='simpleitk')



bb_ = rescale_box_center_size(bbx_center, init_size , asli_volume.shape)
bb_ = np.array([convert_center_to_corners(bbox) for bbox in bb_])



label_p = np.array(label_pred[0])
GT_boxs = gt_bx_ori.copy()
TP_boxs = bb_[label_p == 'TP']
FP_boxs = bb_[label_p == 'FP']

# check_bounding_box(org_label, GT_boxs, TP_boxs, FP_boxs)  


# TP_boxs = [[0,0,0,0,0,0]];FP_boxs = [[0,0,0,0,0,0]]
visualize_labels_and_bboxes_without_original(org_label, GT_boxs, TP_boxs, FP_boxs)
