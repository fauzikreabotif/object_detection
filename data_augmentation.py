"""
Created on May 19 2023
@author: ynomura
"""

import argparse
import numpy as np
from scipy.ndimage import gaussian_filter, zoom

import batchgenerators.augmentations.spatial_transformations as st
import batchgenerators.augmentations.noise_augmentations as noise


def apply_big_aug(org_data, org_label):
    dst_data = np.copy(org_data)
    dst_label = np.copy(org_label)

    for n in range(org_data.shape[0]):

        probabilities = (np.random.rand(9) >= 0.5)

        # Blur
        if probabilities[0]:
            dst_data[n, 0] = noise.augment_gaussian_blur(dst_data[n, 0], (0.25, 1.5))

        # Unsharp masking
        if probabilities[1]:
            alpha = np.random.uniform(10.0, 30.0)
            blured_data = gaussian_filter(dst_data[n, 0], 1.0)
            filtered_blur_data = gaussian_filter(blured_data, 1.0)

            dst_data[n, 0] = blured_data + (blured_data - filtered_blur_data) * alpha
            dst_data[n, 0][dst_data[n, 0] > 1.0] = 1.0
            dst_data[n, 0][dst_data[n, 0] < 0.0] = 0.0

        # Add noise
        if probabilities[2]:
            dst_data[n, 0] = noise.augment_gaussian_noise(dst_data[n, 0], (0.05, 0.2))
            dst_data[n, 0][dst_data[n, 0] > 1.0] = 1.0
            dst_data[n, 0][dst_data[n, 0] < 0.0] = 0.0

        # Shift (brightness)
        if probabilities[3]:
            shift_value = np.random.uniform(-0.1, 0.1)
            dst_data[n, 0] = dst_data[n, 0] + shift_value
            dst_data[n, 0][dst_data[n, 0] > 1.0] = 1.0
            dst_data[n, 0][dst_data[n, 0] < 0.0] = 0.0

        # Gamma correction (contrast)
        if probabilities[4]:
            gamma_value = np.random.uniform(0.5, 4.5)
            dst_data[n, 0] = pow(dst_data[n, 0], 1.0 / gamma_value)

        # Perturbation
        if probabilities[5]:
            magnitude = np.random.uniform(-0.1, 0.1)
            shift_value = np.random.uniform(-0.1, 0.1)
            dst_data[n, 0] = (1.0 + magnitude) * dst_data[n, 0] + shift_value
            dst_data[n, 0][dst_data[n, 0] > 1.0] = 1.0
            dst_data[n, 0][dst_data[n, 0] < 0.0] = 0.0

        # Spatial configuration (rotation, scaling, deformation)
        if probabilities[6] or probabilities[7] or probabilities[8]:
            patch_size = np.array(org_data.shape[2:])

            tmp_data, tmp_label = st.augment_spatial(dst_data[n][np.newaxis, :, :, :, :],
                                                     dst_label[n][np.newaxis, :, :, :, :],
                                                     patch_size,
                                                     16,
                                                     do_elastic_deform=probabilities[6],
                                                     do_rotation=probabilities[7],
                                                     angle_x=(-0.11 * np.pi, 0.11 * np.pi),
                                                     angle_y=(-0.11 * np.pi, 0.11 * np.pi),
                                                     angle_z=(-0.11 * np.pi, 0.11 * np.pi),
                                                     do_scale=probabilities[8],
                                                     scale=(0.85, 1.15))
            dst_data[n] = tmp_data
            dst_label[n] = tmp_label

    return dst_data, dst_label


def get_data(org_data, org_labels, voi_size=32, augmentation_num=2,
             shift_max=16, do_zoom=False, do_rotation90=False,
             do_big_aug=False, shuffle=True):
    
    if do_big_aug:
        do_zoom = False
        do_rotation90 = False
        shift_max = 0
    
    in_ch = org_data.shape[1]
    # print('jmlh layers = '+str(in_ch))
    voi_num_per_lesion = 1 + augmentation_num
    total_voi_num = voi_num_per_lesion * org_data.shape[0]

    base_offset = (org_data.shape[2] - voi_size) // 2

    if shift_max > base_offset:
        shift_max = base_offset

    # Shuffle the original data
    if shuffle:
        shuffle_indices = np.random.permutation(org_data.shape[0])
        shuffled_data = org_data[shuffle_indices]
        shuffled_labels = org_labels[shuffle_indices]
    else:
        shuffled_data = org_data
        shuffled_labels = org_labels

    x = np.zeros([total_voi_num, in_ch, voi_size, voi_size, voi_size]).astype(np.float32)
    y = np.zeros([total_voi_num, 1, voi_size, voi_size, voi_size]).astype(np.uint8)

    for n in range(total_voi_num):

        lesion_idx = n // voi_num_per_lesion
        voi_idx = n % voi_num_per_lesion

        tmp_volume = np.copy(shuffled_data[lesion_idx, :])
        tmp_label = np.copy(shuffled_labels[lesion_idx, 0])

        offset = np.ones(3, dtype=int) * base_offset
        zoom_rate = 1.0

        if voi_idx != 0:
            shift_pos = np.random.randint(-shift_max,
                                          shift_max + 1,
                                          offset.shape)
            offset += shift_pos

            if do_zoom:
                zoom_rate = float(np.random.randint(850, 1151)) / 1000.0
                offset = (offset.astype(np.float) * zoom_rate).astype(np.int)

        if do_zoom:
            zoomed_volume = zoom(tmp_volume[0], zoom_rate, order=1)
            x[n, 0] = zoomed_volume[offset[0]: offset[0] + voi_size,
                                    offset[1]: offset[1] + voi_size,
                                    offset[2]: offset[2] + voi_size]

            if tmp_volume.shape[0] == 2:
                zoomed_volume = zoom(tmp_volume[1], zoom_rate, order=0)
                x[n, 1] = zoomed_volume[offset[0]: offset[0] + voi_size,
                                        offset[1]: offset[1] + voi_size,
                                        offset[2]: offset[2] + voi_size]

            zoomed_label = zoom(tmp_label, zoom_rate, order=1)
            y[n, 0] = zoomed_label[offset[0]: offset[0] + voi_size,
                                   offset[1]: offset[1] + voi_size,
                                   offset[2]: offset[2] + voi_size]

        else:
            x[n] = tmp_volume[:,
                              offset[0]: offset[0] + voi_size,
                              offset[1]: offset[1] + voi_size,
                              offset[2]: offset[2] + voi_size]
            y[n, 0] = tmp_label[offset[0]: offset[0] + voi_size,
                                offset[1]: offset[1] + voi_size,
                                offset[2]: offset[2] + voi_size]

        if voi_idx != 0 and do_rotation90:
            rots = np.floor(4 * np.random.uniform(size=3)).astype(np.int32)

            for c in range(in_ch):
                x[n, c] = np.rot90(x[n, c], rots[0], axes=(1, 0))
                x[n, c] = np.rot90(x[n, c], rots[1], axes=(2, 0))
                x[n, c] = np.rot90(x[n, c], rots[2], axes=(2, 1))

            y[n, 0] = np.rot90(y[n, 0], rots[0], axes=(1, 0))
            y[n, 0] = np.rot90(y[n, 0], rots[1], axes=(2, 0))
            y[n, 0] = np.rot90(y[n, 0], rots[2], axes=(2, 1))

        if voi_idx != 0 and do_big_aug:
            x[n], y[n] = apply_big_aug(x[n][np.newaxis, :, :, :, :],
                                       y[n][np.newaxis, :, :, :, :])

        del tmp_volume, tmp_label

    return x, y


def main():

    parser = argparse.ArgumentParser(
                description='Create augmented VOI data for lesion detection using 3D U-Net',
                add_help=True)
    parser.add_argument('in_file_name',
                        help='File name of input data (.npz format)')
    parser.add_argument('out_file_name',
                        help='File name of output data (.npz format)')
    parser.add_argument('-w', '--width', help='Width of cubic VOI',
                        type=int, default=64)
    parser.add_argument('-a', '--augmentation_num',
                        help='Number of augmentation',
                        type=int, default=0)
    parser.add_argument('-s', '--shift_max',
                        help='Maximum size of shift (default 0 (without shift))',
                        type=int, default=0)
    parser.add_argument('-r', '--do_rotation90',
                        help='Do rotation (90/180/270 degree, True/False)',
                        action='store_true')
    parser.add_argument('-z', '--do_zoom',
                        help='Do zoom [0.85, 1.15]',
                        action='store_true')
    parser.add_argument('--do_multi_layers',
                        help='Do Multi_layers',
                        action='store_true')                    
    parser.add_argument('--do_big_aug',
                        help='Do BigAug',
                        action='store_true')

    args = parser.parse_args()

    loaded_array = np.load(args.in_file_name)
    if args.do_multi_layers:
        org_data = loaded_array['data']
    else:
        org_data = loaded_array['data'][:, np.newaxis, :, :, :]

    org_label = loaded_array['label'][:, np.newaxis, :, :, :]
    print(org_data.shape)

    augmented_data, augmented_label = get_data(org_data, org_label,
                                               voi_size=args.width,
                                               augmentation_num=args.augmentation_num,
                                               shift_max=args.shift_max,
                                               do_zoom=args.do_zoom,
                                               do_rotation90=args.do_rotation90,
                                               do_big_aug=args.do_big_aug,
                                               shuffle=False)
    print(augmented_data.shape)

    augmented_data = np.squeeze(augmented_data)
    augmented_label = np.squeeze(augmented_label)
    print(augmented_data.shape)

    np.savez_compressed(args.out_file_name,
                        data=augmented_data,
                        label=augmented_label)


if __name__ == "__main__":
    main()




