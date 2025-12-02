# -*- coding: utf-8 -*-
"""
Created on Thu Jul 17 14:24:08 2025

@author: rizki
"""
import json 
import numpy as np
import os
from os.path import join
from skimage import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import random
from skimage.transform import resize

os.chdir(r'D:\Repositories\yoloDet')
from f_utilities import do_normalization, convert_center_to_corners, get_voxel_spacing_from_mhd

def box_corner2center(bbx_corners):
    bbx_centers = []
    for bbxi in bbx_corners:
        zmin, ymin, xmin, zmax, ymax, xmax = bbxi
        # Compute the center coordinates
        center_z = (zmin + zmax - 1) / 2.0
        center_y = (ymin + ymax - 1) / 2.0
        center_x = (xmin + xmax - 1) / 2.0
    
        # Compute the dimensions
        depth = zmax - zmin
        height = ymax - ymin
        width = xmax - xmin
        bbx_centers.append([center_z, center_y, center_x, depth, height, width])
    return np.array(bbx_centers)
        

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

def extract_voi_center_crop_and_update_boxes(volume, boxes, crop_size=(96, 96, 96)):
    """
    Extracts a center-cropped VOI and keeps only boxes whose centers are inside the crop.
    No clipping or size recalculation is performed.

    Parameters:
        volume (ndarray): 3D array (D, H, W)
        boxes (ndarray): Array of shape (N, 6): [cx, cy, cz, dx, dy, dz]
        crop_size (tuple): (crop_d, crop_h, crop_w)

    Returns:
        cropped_volume (ndarray): Cropped 3D volume
        new_boxes (ndarray): Updated boxes relative to cropped volume
    """
    D, H, W = volume.shape
    crop_d, crop_h, crop_w = crop_size

    # Calculate cropping indices (centered)
    start_z = max(0, D // 2 - crop_d // 2)
    start_y = max(0, H // 2 - crop_h // 2)
    start_x = max(0, W // 2 - crop_w // 2)

    end_z = start_z + crop_d
    end_y = start_y + crop_h
    end_x = start_x + crop_w

    # Crop the volume
    cropped_volume = volume[start_z:end_z, start_y:end_y, start_x:end_x]

    new_boxes = []
    for box in boxes:
        cx, cy, cz, dx, dy, dz = box

        # Check if center is inside the crop region
        if (start_x <= cx < end_x) and (start_y <= cy < end_y) and (start_z <= cz < end_z):
            # Shift center relative to crop origin
            new_cx = cx - start_x
            new_cy = cy - start_y
            new_cz = cz - start_z

            # Keep original dimensions
            new_boxes.append([new_cx, new_cy, new_cz, dx, dy, dz])

    return cropped_volume, np.array(new_boxes)


def extract_voi_with_multiple_boxes(image, boxes, voi_size=128):
    """
    Extracts VOIs centered at each box center. Keeps only boxes whose centers fall inside the VOI.

    Parameters:
        image (ndarray): 3D array (D, H, W)
        boxes (ndarray): Nx6 array of [cz, cy, cx, dz, dy, dx]
        voi_size (int): Output VOI cube size

    Returns:
        vois: list of VOIs (np.ndarray)
        adjusted_boxes_list: list of adjusted boxes in VOI space
    """
    D, H, W = image.shape
    half_voi = voi_size // 2

    vois = []
    adjusted_boxes_list = []

    for box in boxes:
        cz, cy, cx, dz, dy, dx = box

        # VOI bounds
        z1 = int(np.floor(cz - half_voi))
        y1 = int(np.floor(cy - half_voi))
        x1 = int(np.floor(cx - half_voi))
        z2 = z1 + voi_size
        y2 = y1 + voi_size
        x2 = x1 + voi_size

        # Padding if VOI goes out of bounds
        pad_before = [max(0, -z1), max(0, -y1), max(0, -x1)]
        pad_after  = [max(0, z2 - D), max(0, y2 - H), max(0, x2 - W)]

        z1_clipped = max(0, z1)
        y1_clipped = max(0, y1)
        x1_clipped = max(0, x1)
        z2_clipped = min(D, z2)
        y2_clipped = min(H, y2)
        x2_clipped = min(W, x2)

        voi = image[z1_clipped:z2_clipped, y1_clipped:y2_clipped, x1_clipped:x2_clipped]

        # Pad if needed
        voi = np.pad(
            voi,
            ((pad_before[0], pad_after[0]),
             (pad_before[1], pad_after[1]),
             (pad_before[2], pad_after[2])),
            mode='constant',
            constant_values=0
        )

        # Check shape
        if voi.shape != (voi_size, voi_size, voi_size):
            continue  # skip if VOI is malformed

        # Collect boxes whose center lies within this VOI
        boxes_in_voi = []
        for b in boxes:
            bc_z, bc_y, bc_x, bdz, bdy, bdx = b
            rel_z = bc_z - z1
            rel_y = bc_y - y1
            rel_x = bc_x - x1

            if 0 <= rel_z < voi_size and 0 <= rel_y < voi_size and 0 <= rel_x < voi_size:
                boxes_in_voi.append([
                    rel_z, rel_y, rel_x, bdz, bdy, bdx
                ])

        # Save VOI and boxes only if any valid boxes exist
        if boxes_in_voi:
            vois.append(voi)
            adjusted_boxes_list.append(np.array(boxes_in_voi))

    return vois, adjusted_boxes_list


def compute_target_shape_from_spacing(ct_shape, old_spacing_xyz, new_spacing_xyz):
    """
    ct_shape: (D, H, W) in voxel indices
    old_spacing_xyz: (sx, sy, sz) from get_voxel_spacing_from_mhd (mm)
    new_spacing_xyz: desired spacing (sx_new, sy_new, sz_new) in mm

    Returns:
        target_shape: (D_new, H_new, W_new)
    """
    # Your volume is (z, y, x) = (D, H, W)
    D, H, W = ct_shape

    sx_old, sy_old, sz_old = old_spacing_xyz  # from mhd, usually (x,y,z)
    sx_new, sy_new, sz_new = new_spacing_xyz

    # Convert to (spacing_z, spacing_y, spacing_x)
    old_spacing_zyx = np.array([sz_old, sy_old, sx_old], dtype=np.float32)
    new_spacing_zyx = np.array([sz_new, sy_new, sx_new], dtype=np.float32)

    # physical_size = size * spacing  →  new_size = phys / new_spacing
    old_shape_zyx = np.array([D, H, W], dtype=np.float32)

    target_shape_zyx = np.round(old_shape_zyx * (old_spacing_zyx / new_spacing_zyx)).astype(int)

    # Ensure at least 1 voxel in each dimension
    target_shape_zyx = np.maximum(target_shape_zyx, 1)

    return tuple(target_shape_zyx.tolist())  # (D_new, H_new, W_new)

from scipy.ndimage import shift as ndi_shift

def _rotate_90(coord1, coord2, size1, size2, k):
    """Rotate a 2D point (coord1, coord2) 90° counter-clockwise `k` times in a plane of shape (size1, size2)."""
    for _ in range(k):
        coord1, coord2 = coord2, size1 - 1 - coord1
        size1, size2 = size2, size1  # update after each rotation
    return coord1, coord2

def augment_vois_numpy(vois, boxes, n_augment=1, shift=5, rotate=True, shuffle=True):
    """
    Apply random shift and rotation to each VOI and its corresponding boxes.
    Keeps only boxes whose centers are within the VOI bounds.
    
    Parameters:
        vois: list of np.ndarray (3D arrays)
        boxes: list of list of boxes [ [cz, cy, cx, dz, dy, dx], ... ]
        n_augment: number of augmentations per VOI
        shift: maximum random shift
        rotate: apply 90-degree rotation
        shuffle: shuffle the final result

    Returns:
        aug_vois: list of augmented 3D volumes (same shape as input)
        aug_boxes: list of corresponding updated boxes
    """
    aug_vois = []
    aug_boxes = []

    for voi, box_list in zip(vois, boxes):
        D, H, W = voi.shape

        for _ in range(n_augment):
            new_voi = np.copy(voi)
            shifted_boxes = []

            # ----------------------- SHIFT -----------------------
            dz = dy = dx = 0
            if shift > 0:
                dz = np.random.randint(-shift, shift + 1)
                dy = np.random.randint(-shift, shift + 1)
                dx = np.random.randint(-shift, shift + 1)

                new_voi = ndi_shift(new_voi.astype(np.float32), shift=(dz, dy, dx), mode='constant', cval=0)

            # Shift or copy boxes
            for box in box_list:
                cz, cy, cx, dz_, dy_, dx_ = box
                new_cz = cz + dz
                new_cy = cy + dy
                new_cx = cx + dx
                shifted_boxes.append([new_cz, new_cy, new_cx, dz_, dy_, dx_])

            # --------------------- ROTATION ---------------------
            if rotate:
                axis_order = [(1, 2), (0, 2), (0, 1)]
                k = random.randint(1, 3)
                a = random.randint(0, 2)
                axes = axis_order[a]

                new_voi = np.rot90(new_voi, k=k, axes=axes)
                D, H, W = new_voi.shape

                for i in range(len(shifted_boxes)):
                    cz, cy, cx, dz_, dy_, dx_ = shifted_boxes[i]

                    if axes == (1, 2):  # yx-plane
                        cx, cy = _rotate_90(cx, cy, W, H, k)
                        if k % 2 == 1:
                            dx_, dy_ = dy_, dx_
                    elif axes == (0, 2):  # zx-plane
                        cx, cz = _rotate_90(cx, cz, W, D, k)
                        if k % 2 == 1:
                            dx_, dz_ = dz_, dx_
                    elif axes == (0, 1):  # zy-plane
                        cy, cz = _rotate_90(cy, cz, H, D, k)
                        if k % 2 == 1:
                            dy_, dz_ = dz_, dy_

                    shifted_boxes[i] = [cz, cy, cx, dz_, dy_, dx_]

            # --------------------- FILTER BOXES ---------------------
            filtered_boxes = []
            for b in shifted_boxes:
                cz, cy, cx, *_ = b
                if 0 <= cz < D and 0 <= cy < H and 0 <= cx < W:
                    filtered_boxes.append(b)

            # Add only if valid boxes remain
            if len(filtered_boxes) > 0:
                aug_vois.append(new_voi)
                aug_boxes.append(filtered_boxes)

    # Shuffle if needed
    if shuffle:
        combined = list(zip(aug_vois, aug_boxes))
        random.shuffle(combined)
        aug_vois, aug_boxes = zip(*combined)
        aug_vois, aug_boxes = list(aug_vois), list(aug_boxes)

    return aug_vois, aug_boxes


def eliminate_clip_boxes_to_voi(boxes, voi_shape):
    """
    Clips multiple 3D boxes to the given VOI shape and removes boxes whose centers lie outside.

    Parameters:
        boxes (ndarray): Array of shape (N, 6), where each box is [cz, cy, cx, dz, dy, dx].
        voi_shape (tuple): Shape of the VOI (D, H, W).

    Returns:
        clipped_boxes (ndarray): Array of valid clipped boxes within the VOI.
    """
    D, H, W = voi_shape
    valid_boxes = []

    for box in boxes:
        cz, cy, cx, dz, dy, dx = box
        zmin = cz - dz / 2
        zmax = cz + dz / 2
        ymin = cy - dy / 2
        ymax = cy + dy / 2
        xmin = cx - dx / 2
        xmax = cx + dx / 2

        # Check if the box center is within the VOI
        if not (0 <= cz < D and 0 <= cy < H and 0 <= cx < W):
            continue  # skip this box

        # Clip the box bounds to the VOI
        zmin = max(0, zmin)
        zmax = min(D, zmax)
        ymin = max(0, ymin)
        ymax = min(H, ymax)
        xmin = max(0, xmin)
        xmax = min(W, xmax)

        # Recalculate center and size
        dz_clipped = zmax - zmin
        dy_clipped = ymax - ymin
        dx_clipped = xmax - xmin
        cz_clipped = zmin + dz_clipped / 2
        cy_clipped = ymin + dy_clipped / 2
        cx_clipped = xmin + dx_clipped / 2

        clipped_box = [cz_clipped, cy_clipped, cx_clipped, dz_clipped, dy_clipped, dx_clipped]
        valid_boxes.append(clipped_box)

    return np.array(valid_boxes, dtype=np.float32)

def process_vois_V2(
    split_ids,
    voi_size=128,
    CTv=[-1000, 1000],
    im_nor=[-1, 1],
    new_spacing_xyz=(1.25, 1.25, 1.25)
):
    """
    split_ids: list of filenames (e.g. ['001.mha', ...])
    is_iso: kept for backward compatibility (can ignore or remove later)
    use_new_spacing: if True, resample CT and boxes to new_spacing_xyz (mm)
    new_spacing_xyz: desired spacing in mm, tuple (sx_new, sy_new, sz_new)
    NB: HATI-HATI, beda urutan spacing!!!!
    """

    all_vois = []
    all_boxes = []

    for id_file in split_ids:
        # id_file like '001.mha' → id_ = '001'
        id_ = id_file
        print(f"Processing : {id_}")

        # Load image and boxes
        ct_path = join(datapath, 'train_images', id_ + '.mha')
        box_path = join(datapath, 'train_boxes', id_ + '.json')

        ct = io.imread(ct_path)              # (D, H, W)
        box = load_jsonnya(box_path)         # array of [zmin, ymin, xmin, zmax, ymax, xmax]

        # ===== 1) Spacing-based resampling (recommended) =====

        # get voxel spacing from mhd (assumed order: (sx, sy, sz) mm)
        old_spacing_xyz = get_voxel_spacing_from_mhd(ct_path)  # fracture dataset : #[x,y,z]
        print("Old spacing (x,y,z):", old_spacing_xyz)
        print("New spacing (x,y,z):", new_spacing_xyz)

        # Compute new shape in (D,H,W)
        # NB: HATI-HATI, beda urutan spacing!!!!
        target_shape = compute_target_shape_from_spacing(
            ct_shape=ct.shape, #(D,H,W)
            old_spacing_xyz=old_spacing_xyz, #(x,y,z) or (H,W,D)!!!!!
            new_spacing_xyz=new_spacing_xyz
        )
        print("Target shape (D,H,W):", target_shape)

        # Resize CT and boxes to that shape
        ct, resized_boxes = resize_ct_and_boxes_to_target(
            ct, box, target_shape=target_shape
        )
        box = np.array(resized_boxes, dtype=np.float32)

        # ===== 3) Convert boxes to center format and continue as before =====
        bbx_cens = box_corner2center(box)              # [cz, cy, cx, dz, dy, dx]
        normalized_volume = do_normalization(ct, CTv, im_nor)

        vois, adj_boxes = extract_voi_with_multiple_boxes(
            normalized_volume,
            bbx_cens,
            voi_size=voi_size
        )

        all_vois.extend(vois)
        all_boxes.extend(adj_boxes)

    return all_vois, all_boxes
import matplotlib.patches as patches

def visualize_gt(image, ground_truth, slice_idx):
    """
    Visualize predictions and ground truth bounding boxes overlaid on the original image.
    
    Parameters:
        image (ndarray): 3D array (depth x height x width), the original image.
        predictions (list): List of predicted bounding boxes, format: [zmin, xmin, ymin, zmax, xmax, ymax].
    
        ground_truth (list): List of ground truth bounding boxes, format: [zmin, xmin, ymin, zmax, xmax, ymax].
    """
    # for slice_idx in range(image.shape[0]):  # Iterate through slices
    # Initialize a plot for the current slice
    plt.figure(figsize=(8, 8))
    plt.imshow(image[slice_idx], cmap='gray')
    plt.title(f"Slice {slice_idx}")
    # Plot ground truth bounding boxes (green)
    for bbox in ground_truth:
        zmin, xmin, ymin, zmax, xmax, ymax = bbox
        if zmin <= slice_idx <= zmax:  # Check if the bbox overlaps the slice
            rect = patches.Rectangle(
                (ymin, xmin),  # Bottom-left corner (flip x and y)
                ymax - ymin,   # Width (ymax - ymin)
                xmax - xmin,   # Height (xmax - xmin)
                linewidth=2, edgecolor='green', facecolor='none', linestyle='--'
            )
            plt.gca().add_patch(rect)  # Add rectangle to the plot
            
    # Display the plot
    plt.axis('off')
    plt.show()
    
        
    
CTv =  [-100, 1000] #  [1,1800] (Ukai), [-100, 1000] (Liang Jin 2020)
im_nor = [0,1]
voi_size = 128
voi_croped = 96
new_spacing_xyz=(1.25, 1.25, 1.25)
is_iso = True #upadate 20251010
mark = 'iso125_voi128_jin_v2'

# =========  

datapath = r'D:\Fracture_dataset\PENGWIN'
groups = list(range(1, 11))

for ig in groups:
    #ig=groups[0]
    

    in_path_list = []
    with open(join(datapath, 'npz_V2', 'group_list', f'group{ig}.txt'), 'r') as fp:
        for line in fp:
            in_path_list.append(line.rstrip('\r\n'))

    # Run for all splits
    all_vois, all_boxes = process_vois_V2(
        in_path_list,
        voi_size=voi_size,
        CTv=CTv,
        im_nor=im_nor,
    )
    
    save_dir = join(datapath, 'npz_V2', mark)
    
    # ============  for training set ===============
    os.makedirs(save_dir, exist_ok=True)
    np.savez_compressed(
        join(save_dir, f'group{ig}.npz'),
        vois=np.stack(all_vois),
        boxes=np.array(all_boxes, dtype=object)
    )
    
    # ============  for validation set ===============
    aug_all_vois, aug_all_boxes = augment_vois_numpy(all_vois, all_boxes, n_augment=4, shift=16, rotate=True, shuffle=False)
    adj_aug_all_vois = []; adj_aug_all_boxes = []
    for av, ab in zip(aug_all_vois, aug_all_boxes):
        av, ab = extract_voi_center_crop_and_update_boxes(av, ab, crop_size=(voi_croped, voi_croped, voi_croped))
        adj_aug_all_vois.append(av); adj_aug_all_boxes.append(ab)
        
    # Save as npz
    np.savez_compressed(
        join(save_dir, f"group{ig}_voi{voi_croped}_aug4_rotshift.npz"),
        vois=np.stack(adj_aug_all_vois),
        boxes=np.array(adj_aug_all_boxes, dtype=object)
    )
    


# =============================================================================
# =================    Check  Extracted VOI and bbox  =========================
# =============================================================================
# Note: the augmentation has beed checked at 20250722

data = np.load(r"G:\PENGWIN\npz\iso125_voi128_ukai_v2\group1.npz", allow_pickle=True)

# Access the arrays
vois = data["vois"]       # Shape: (N, 128, 128, 128)
boxes = list(data["boxes"])     # Shape: (N, M, 6) — if multiple boxes per VOI


vois = all_vois.copy()
boxes = list(all_boxes)
# correct if --> the ploted location is correct

for case in range(200):
    # case=1; islice = 66
    
    print(boxes[case])
    bbx = eliminate_clip_boxes_to_voi(boxes[case], (128,128,128))
    # if len(boxes[case])!=len(bbx):
    #     print(case)
    bi = np.array([convert_center_to_corners(bi) for bi in boxes[case]]).astype(np.uint16)
    visualize_gt(vois[case], bi, 64)
    
    
    for isl in boxes[case]:
        # print(isl)
        
        
        



vois = [np.zeros((96, 96, 96)) for _ in range(5)]
boxes = [ [[48, 48, 48, 10, 10, 10]] for _ in range(5) ]  # 1 box per VOI

aug_vois, aug_boxes = augment_vois_numpy(vois, boxes, n_augment=2)
print(len(aug_vois))  # should be 10