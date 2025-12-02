"""
Body trunk extraction using multiprocessing and CuPy
Created on Mar 18 2025
@author: ynomura
"""

import cupy as cp
import gc
import multiprocessing as mp
import numpy as np
import skimage.io
import time
from os.path import join
import os
from concurrent.futures import ProcessPoolExecutor
from cupyx.scipy import ndimage as cp_ndimage
from multiprocessing import shared_memory, current_process
from scipy import ndimage
import SimpleITK as sitk

def get_voxel_spacing_from_mhd(mhd_file_name):
    reader = sitk.ImageFileReader()
    reader.SetFileName(mhd_file_name)
    reader.ReadImageInformation()
    return reader.GetSpacing()

def _circle_structure(radius):
    
    width = radius * 2 + 1
    y,x = np.ogrid[-radius:width-radius, -radius:width-radius]
    structure = x * x + y * y <= radius * radius

    return structure.astype(np.uint8)  


def _spherical_structure_cupy(radius):
    
    width = radius * 2 + 1
    z,y,x = cp.ogrid[-radius:width-radius,
                     -radius:width-radius,
                     -radius:width-radius]
    structure = x * x + y * y + z * z <= radius * radius

    return structure.astype(cp.uint8)


def _extract_body_trunk_in_axial_slice(img, threshold=-150):
    
    binary_img = (img >= threshold).astype(np.uint8)
    
    # remove bed etc.
    structure = _circle_structure(2)
    binary_img = ndimage.binary_opening(binary_img, structure)
    binary_img = ndimage.binary_fill_holes(binary_img)
    binarized_cnt = float(np.sum(binary_img))
    
    structure = np.ones([3,3])
    labeled, num_labels = ndimage.label(binary_img, structure)
    
    # Extract body region
    histogram = ndimage.histogram(labeled, 1, num_labels, num_labels)
    
    sorted_idx = np.argsort(-histogram)
    extracted_label_cnt = 0
    ratio_of_extracted_ratio = 0.0
    
    for n in range(num_labels):
        if ratio_of_extracted_ratio > 0.9:
            labeled[labeled == sorted_idx[n] + 1] = 0
        else:     
            extracted_label_cnt += histogram[sorted_idx[n]]
            ratio_of_extracted_ratio = float(extracted_label_cnt) / binarized_cnt

    binary_img = (labeled > 0).astype(np.uint8)
    
    return binary_img.astype(np.uint8)


def process_slices(shm_name, out_shm_name, shape, dtype, slice_range, threshold):

    # Attach shared memory
    shm = shared_memory.SharedMemory(name=shm_name)
    out_shm = shared_memory.SharedMemory(name=out_shm_name)

    # Restore input image from shared memory
    img = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
    out_img = np.ndarray(shape, dtype=np.uint8, buffer=out_shm.buf)

    # Local copy of data in the slice range
    local_slices = img[slice_range[0]:slice_range[1]].copy()

    # processing for each slice
    processed_slices = np.array([_extract_body_trunk_in_axial_slice(slice_2d, threshold) for slice_2d in local_slices], dtype=np.uint8)

    # Write processing results to shared memory
    out_img[slice_range[0]:slice_range[1]] = processed_slices

    # Close shared memory
    shm.close()
    out_shm.close()


def body_trunk_extraction_parallel_cupy(volume, threashold=-150, num_workers=None):

    D, H, W = volume.shape
    dtype = volume.dtype

    # Set workers for CPU based on the number of CPU cores
    if num_workers is None:
        num_workers = mp.cpu_count()    

    # Allocation of shared memory
    shm = shared_memory.SharedMemory(create=True, size=volume.nbytes)
    out_shm = shared_memory.SharedMemory(create=True, size=D * H * W * np.uint8().nbytes)

    # Copy to shared memory
    shared_array = np.ndarray(volume.shape, dtype=volume.dtype, buffer=shm.buf)
    shared_out_array = np.ndarray(volume.shape, dtype=np.uint8, buffer=out_shm.buf)
    np.copyto(shared_array, volume)

    # Slices are evenly divided per worker
    slice_ranges = [(i * D // num_workers, (i + 1) * D // num_workers) for i in range(num_workers)]

    # Parallel processing (CPU)
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [
            executor.submit(process_slices, shm.name, out_shm.name, (D, H, W), dtype, slice_range, threashold)
            for slice_range in slice_ranges
        ]
        for future in futures:
            future.result()

    # Retrive data from shared memory and transfer to GPU
    data_gpu  = cp.array(shared_out_array, dtype=np.uint8)

    # Free shared memory
    shm.close()
    shm.unlink()
    out_shm.close()
    out_shm.unlink()

    # Post psocessing (GPU)
    # Extract the largest region
    labeled, num_labels = cp_ndimage.label(data_gpu , cp.ones([3,3,3]))    
        
    histogram = cp_ndimage.histogram(labeled, 1, num_labels, num_labels)
    largest_idx = cp.argmax(histogram)
    data_gpu  = (labeled == largest_idx + 1).astype(cp.uint8)

    # Delete unused data in GPU
    del labeled
    gc.collect()

    # refinement 
    radius = 3        
    structure = _spherical_structure_cupy(radius)
    data_gpu = cp.pad(data_gpu, radius+1, 'constant')
    data_gpu = cp_ndimage.binary_closing(data_gpu, structure)    
    data_gpu = cp_ndimage.binary_fill_holes(data_gpu)

    data_gpu = data_gpu[radius+1:radius+1+volume.shape[0],\
                        radius+1:radius+1+volume.shape[1],
                        radius+1:radius+1+volume.shape[2]].astype(cp.uint8)

    # transfer to CPU
    return cp.asnumpy(data_gpu)

#### ==========  For Bleeding dataset  ==================
# if __name__ == "__main__":
#     data_npz = '/mnt/d/Bleeding_DATA/split_withouthead'
#     root_data = '/mnt/d/Bleeding_DATA/full'
#     target = '/mnt/d/Bleeding_experiment_ObjDet/experiments/anedet_e100_sc_exp'
#     # in_mhd_file_name = "ZA-053_001/original.mhd"
#     dats = range(1,7)
#     times = [] 
#     for i in dats:
#         print('f(fold:{i})')
#         data_npz_i = join(data_npz, 'group_'+str(i)+'.txt')
#         in_path_list = []
#         with open(data_npz_i, 'r') as fp:
#             for line in fp:
#                 in_path_list.append(line.rstrip('\r\n'))

#         for ib, bi in enumerate(in_path_list): # each case
#             in_mhd_file_name = join(root_data, bi, "original.mhd")
#             org_volume = skimage.io.imread(in_mhd_file_name, plugin='simpleitk')
#             voxel_spacing = get_voxel_spacing_from_mhd(in_mhd_file_name)

#             start = time.perf_counter()
#             body_mask = body_trunk_extraction_parallel_cupy(org_volume)
#             end = time.perf_counter()

#             times.append(end-start)

#             print(f"Elapsed time: {end-start:.2f} [sec]")

#     times = np.array(times)
#     np.savez(join(target, 'time_only4_bodyExtc.npz'), time = times)

#     # mhd_io.export_to_mhd_and_raw("body_mask.mhd", body_mask, voxel_spacing, True)


# =============  for fracture dataset  =======================
if __name__ == "__main__":
    datapath = '/mnt/d/Fracture_dataset/PENGWIN'
    list_ids = os.listdir(join(datapath,'train_images' ))
    # validation_ids = list_ids[0:5]
    testing_ids = list_ids[40:50]
    # training_ids = list_ids[10:30]
    for id_file in testing_ids: # each case
        id_ = id_file[:-4]  # remove .mha
        print(f"Processing : {id_}")
        ct = skimage.io.imread(join(datapath, 'train_images', id_ + '.mha'))
        start = time.perf_counter()
        body_mask = body_trunk_extraction_parallel_cupy(ct).astype(np.uint8)
        end = time.perf_counter()

        times = end-start

        print(f"Elapsed time: {end-start:.2f} [sec]")
        np.savez(join(datapath, 'train_bodymask', id_+'_body_mask_n_time.npz'), body_mask = body_mask, time = times)

    # mhd_io.export_to_mhd_and_raw("body_mask.mhd", body_mask, voxel_spacing, True)
