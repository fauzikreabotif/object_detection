# -*- coding: utf-8 -*-
"""
Created on Tue Oct  1 11:51:06 2024

@author: rizki
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import random
import os
import SimpleITK as sitk
from scipy.ndimage import zoom
import csv
from collections import defaultdict

def augment_patch_and_bbox(image, bbox, output_size=(96, 96, 96), shift_max=5):
    """
    Augment a 3D patch and its bounding box with random shifting, rotation, and flipping.

    Args:
        image (numpy.ndarray): Input 3D image patch of size [patch_size, patch_size, patch_size].
        bbox (tuple): Bounding box in format (center_x, center_y, center_z, width, height, depth).
        output_size (tuple): Desired output size for the augmented patch (output_width, output_height, output_depth).
        shift_max (int): Maximum shift in each direction.

    Returns:
        tuple: (cropped_image, adjusted_bbox) where cropped_image is the augmented image 
               and adjusted_bbox is the updated bounding box.
    """
    patch_size = image.shape  # Get the size of the input image
    assert len(patch_size) == 3, "Image must be 3D."

    # Random shift along x, y, z
    shift_x = random.randint(-shift_max, shift_max)
    shift_y = random.randint(-shift_max, shift_max)
    shift_z = random.randint(-shift_max, shift_max)

    # Shift the image
    shifted_image = np.roll(image, shift=(shift_x, shift_y, shift_z), axis=(0, 1, 2))

    # Random rotation (90 degrees)
    rotation_axis = random.choice(['x', 'y', 'z'])
    if rotation_axis == 'x':
        shifted_image = np.rot90(shifted_image, k=random.randint(1, 3), axes=(1, 2))
    elif rotation_axis == 'y':
        shifted_image = np.rot90(shifted_image, k=random.randint(1, 3), axes=(0, 2))
    elif rotation_axis == 'z':
        shifted_image = np.rot90(shifted_image, k=random.randint(1, 3), axes=(0, 1))

    # Crop the shifted image to the output size
    start_x = (patch_size[0] - output_size[0]) // 2
    start_y = (patch_size[1] - output_size[1]) // 2
    start_z = (patch_size[2] - output_size[2]) // 2

    end_x = start_x + output_size[0]
    end_y = start_y + output_size[1]
    end_z = start_z + output_size[2]

    cropped_image = shifted_image[start_x:end_x, start_y:end_y, start_z:end_z]

    # Adjust the bounding box coordinates relative to the cropped image
    adjusted_center_x = bbox[0] + shift_x - start_x
    adjusted_center_y = bbox[1] + shift_y - start_y
    adjusted_center_z = bbox[2] + shift_z - start_z

    # Ensure bounding box dimensions are valid for the cropped image
    adjusted_width = min(bbox[3], output_size[0])
    adjusted_height = min(bbox[4], output_size[1])
    adjusted_depth = min(bbox[5], output_size[2])

    return cropped_image, (adjusted_center_x, adjusted_center_y, adjusted_center_z, adjusted_width, adjusted_height, adjusted_depth)

def load_mhd(ct_scan_path):
    """
    Load a .mhd file and return the CT scan and original spacing.

    Args:
        ct_scan_path (str): Path to the .mhd file.

    Returns:
        tuple: CT scan as a numpy array and original spacing as a tuple.
    """
    image = sitk.ReadImage(ct_scan_path)
    ct_scan = sitk.GetArrayFromImage(image)  # Converts to (depth, height, width)
    original_spacing = image.GetSpacing()  # Get the original spacing
    return ct_scan, original_spacing

def get_origin_from_mhd(mhd_file_path):
    """
    Extract the origin from an .mhd file.

    Args:
        mhd_file_path (str): Path to the .mhd file.

    Returns:
        list: The origin of the scan in the format [x, y, z].
    """
    origin = None
    with open(mhd_file_path, 'r') as f:
        for line in f:
            if line.startswith('Offset') or line.startswith('Origin'):
                origin_str = line.split('=')[1].strip()  # Get the value after '='
                origin = list(map(float, origin_str.split()))  # Convert to list of floats
                break
    
    if origin is None:
        raise ValueError("Origin/Offset not found in .mhd file.")
    
    return origin

def do_normalization(in_volume, in_range, out_range=[0.0, 1.0]):
    dst_volume = np.copy(in_volume)
    slope = (float(out_range[1]) - float(out_range[0]))\
            / (float(in_range[1]) - float(in_range[0]))
    dst_volume = (dst_volume.astype(np.float64) - float(in_range[0])) * slope \
                 + float(out_range[0])
    dst_volume[dst_volume < out_range[0]] = out_range[0]
    dst_volume[dst_volume > out_range[1]] = out_range[1]
    return dst_volume

def real_world_to_voxel(center_coords, diameter, origin, spacing):
    """
    Convert real-world coordinates (center) and diameter to voxel space.
    
    Args:
        center_coords (list or array): [x, y, z] coordinates in real-world space (mm).
        diameter (float): Diameter of the nodule in mm.
        origin (list or array): [x, y, z] origin of the scan in real-world space.
        spacing (list or array): [x, y, z] voxel spacing (mm).
    
    Returns:
        tuple: Voxel coordinates of the center (as a numpy array) and radius (in voxels).
    """
    center_coords = np.array(center_coords)
    origin = np.array(origin)
    spacing = np.array(spacing)
    
    # Convert center coordinates to voxel space
    voxel_center = (center_coords - origin) / spacing
    voxel_center = np.round(voxel_center).astype(int)  # Round to nearest voxel index
    
    # Convert diameter to radius in voxel space
    voxel_radius = (diameter / 2) / spacing  # Convert diameter to radius (diameter/2)
    
    return voxel_center, voxel_radius


def apply_isotropic_transformation(ct_scan, target_shape):
    """
    Apply isotropic transformation to the CT scan using linear interpolation.
    
    Args:
        ct_scan (numpy.ndarray): Input 3D CT scan.
        target_shape (tuple): Desired output shape for the isotropic transformation.

    Returns:
        tuple: Transformed CT scan and scaling factors.
    """
    # Calculate zoom factors to achieve the desired output shape
    zoom_factors = np.array(target_shape) / np.array(ct_scan.shape)
    transformed_ct_scan = zoom(ct_scan, zoom_factors, order=1)  # Order=1 for linear interpolation
    return transformed_ct_scan, zoom_factors  # Return the scaling factors

def adjust_bounding_box(bbox, scale_factors):
    """
    Adjust bounding box coordinates based on scaling factors.

    Args:
        bbox (tuple): Original bounding box (xmin, ymin, zmin, xmax, ymax, zmax).
        scale_factors (numpy.ndarray): Factors by which each dimension was scaled.

    Returns:
        tuple: Adjusted bounding box.
    """
    adjusted_bbox = tuple(int(np.round(coord * scale)) for coord, scale in zip(bbox, scale_factors))
    return adjusted_bbox

def extract_patch(ct_scan, center, patch_size=96,  is_positive=True):
    """Extract a 3D patch from the CT scan based on the center and patch size."""
    z, y, x = center
    half_size = patch_size // 2
    patch = ct_scan[z-half_size:z+half_size, y-half_size:y+half_size, x-half_size:x+half_size]
    
    # Normalize the patch
    patch = do_normalization(patch, [-1000, 0], out_range=[0.0, 1.0])
    bbox = (x, y, z, patch_size, patch_size, patch_size)  # Bounding box as an example
    return patch, bbox

def sample_negative_patches(ct_scan, num_samples, annotation, patch_size=96):
    """Sample random negative patches from the CT scan."""
    negative_patches = []
    shape = ct_scan.shape
    
    for _ in range(num_samples):  # Need more negative samples
        while True:
            # Random center for negative patch
            center = [random.randint(patch_size//2, dim - patch_size//2) for dim in shape]
            if not is_near_nodule(center, annotation['nodules']):
                patch = extract_patch(ct_scan, center, is_positive=False)
                negative_patches.append(patch)
                break
    return negative_patches

def is_near_nodule(center, nodules, threshold=30):
    """Check if a given center is near any nodule."""
    for nodule in nodules:
        distance = np.linalg.norm(np.array(center) - np.array(nodule['center']))
        if distance < threshold:  # Too close to a nodule
            return True
    return False

def get_patches(ct_scan_paths, annotations, target_spacing):
    positive_patches = []
    negative_patches = []
    
    for ct_scan_path, annotation in zip(ct_scan_paths, annotations):
        # Load the CT scan from the .mhd file
        ct_scan, original_spacing = load_mhd(ct_scan_path)

        # Calculate target output shape based on original spacing
        original_shape = ct_scan.shape
        target_shape = tuple(int(np.round(spacing / target)) for spacing, target in zip(original_spacing, target_spacing))

        # Apply isotropic transformation and get scaling factors
        ct_scan, scale_factors = apply_isotropic_transformation(ct_scan, target_shape)

        for nodule in annotation['nodules']:
            # Adjust nodule bounding box
            adjusted_bbox = adjust_bounding_box(nodule['bbox'], scale_factors)
            # Extract positive patch around adjusted nodule location
            patch, bbox = extract_patch(ct_scan, nodule['center'], is_positive=True)
            positive_patches.append((patch, adjusted_bbox))  # Use adjusted bbox
        
        # Extract negative patches (random locations not overlapping with nodules)
        num_negative = len(annotation['nodules'])  # Balance negative patches with positive
        negative_patches.extend(sample_negative_patches(ct_scan, num_negative, annotation))

    return positive_patches, negative_patches

class Luna16Dataset(Dataset):
    def __init__(self, ct_scan_paths, annotations, target_spacing=(1, 1, 1), augment=False, num_augmented_samples=1):
        """
        Args:
            ct_scan_paths: List of paths to the CT scan files (.mhd format).
            annotations: List of dictionaries where each dictionary contains 
                         positive nodule locations for the corresponding scan.
            target_spacing: Desired isotropic spacing in mm (e.g., (1, 1, 1)).
            augment: Boolean, whether to apply augmentation during training.
            num_augmented_samples: Number of augmented versions to generate for each positive patch.
        """
        self.ct_scan_paths = ct_scan_paths
        self.annotations = annotations
        self.target_spacing = target_spacing
        self.augment = augment
        self.num_augmented_samples = num_augmented_samples

        # Extract positive and negative patches
        self.positive_patches, self.negative_patches = get_patches(ct_scan_paths, annotations, target_spacing)

        # Ensure negative patches are sampled to match the total number of positive patches (including augmentations)
        total_positive_patches = len(self.positive_patches) * self.num_augmented_samples
        self.negative_patches = random.sample(self.negative_patches, total_positive_patches)

    def __len__(self):
        return len(self.positive_patches) * self.num_augmented_samples
    
    def __getitem__(self, idx):
        """Get a pair of positive and negative patches (balanced), including augmentation."""
        patch_idx = idx // self.num_augmented_samples  # Determine the base patch index
        is_augmented = self.augment and idx % self.num_augmented_samples != 0  # Check if it's augmented
        
        pos_patch, pos_bbox = self.positive_patches[patch_idx]
        neg_patch = self.negative_patches[patch_idx]

        # Convert to torch tensors
        pos_patch = torch.tensor(pos_patch, dtype=torch.float32)
        neg_patch = torch.tensor(neg_patch, dtype=torch.float32)

        # Apply augmentations only to positive patches
        if self.augment and is_augmented:
            pos_patch, pos_bbox = augment_patch_and_bbox(pos_patch, pos_bbox)

        return pos_patch, neg_patch, pos_bbox  # Return the bounding box as well

def read_txt_to_list(file_path):
    with open(file_path, 'r') as file:
        # Read the lines and strip newlines
        lines = [line.strip() for line in file.readlines()]
    return lines
def find_files_with_name_part(start_dir, name_part):
    matches = []
    for dirpath, dirnames, filenames in os.walk(start_dir):
        for filename in filenames:
            if name_part in filename:
                matches.append(os.path.join(dirpath, filename))
    return matches
def load_annotations(csv_file_path):
    # Create a dictionary to store the data, where each ID has a list of coordinates
    annotations_dict = defaultdict(list)

    # Open and read the CSV file
    with open(csv_file_path, 'r') as csvfile:
        reader = csv.reader(csvfile)
        next(reader)  # Skip the header if it exists

        # Loop over each row in the CSV
        for row in reader:
            ID = row[0]
            center_x = float(row[1])
            center_y = float(row[2])
            center_z = float(row[3])
            radius = float(row[4])

            # Append the coordinate and radius data for each ID
            annotations_dict[ID].append([center_x, center_y, center_z, radius])

    return annotations_dict
LUNAdata = r'D:\LUNA16\allset'
train_list = read_txt_to_list(r'D:\LUNA16\split\train_fold1.txt')
ct_scan_paths = [find_files_with_name_part(LUNAdata, i)[0] for i in train_list]
annot_path = r'D:\LUNA16\annotations.csv'
annotations =  load_annotations(annot_path)

positive_patches = []
negative_patches = []

for ct_id in train_list:
    # ct_id = train_list[0]
    ct_scan_path = find_files_with_name_part(LUNAdata, ct_id)[0] #-> .mhd
    annotatation = annotations[ct_id]
    # Load the CT scan from the .mhd file
    ct_scan, original_spacing = load_mhd(ct_scan_path)
    
    # Calculate target output shape based on original spacing
    original_shape = ct_scan.shape
    target_shape = tuple(int(np.round(spacing / target)) for spacing, target in zip(original_spacing, target_spacing))

    # Apply isotropic transformation and get scaling factors
    ct_scan, scale_factors = apply_isotropic_transformation(ct_scan, target_shape)

    for nodule in annotation['nodules']:
        # Adjust nodule bounding box
        adjusted_bbox = adjust_bounding_box(nodule['bbox'], scale_factors)
        # Extract positive patch around adjusted nodule location
        patch, bbox = extract_patch(ct_scan, nodule['center'], is_positive=True)
        positive_patches.append((patch, adjusted_bbox))  # Use adjusted bbox
    
    # Extract negative patches (random locations not overlapping with nodules)
    num_negative = len(annotation['nodules'])  # Balance negative patches with positive
    negative_patches.extend(sample_negative_patches(ct_scan, num_negative, annotation))
    
        

positive_patches, negative_patches = get_patches(train_list, annotations, target_spacing = (1, 1, 1))






# Create DataLoader
def create_dataloader(ct_scans, annotations, batch_size=4, augment=False, num_augmented_samples=1):
    dataset = Luna16Dataset(ct_scans, annotations, augment=augment, num_augmented_samples=num_augmented_samples)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader
