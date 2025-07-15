# -*- coding: utf-8 -*-
"""
Created on Tue Jan 14 10:20:52 2025

@author: rizki
"""

import torch
import torch.nn as nn
import pandas as pd

def record_loss(loss_records, epoch, avg_total_loss, avg_conf_loss, avg_loss_coord, avg_loss_dims, file_path="training_losses.xlsx"):
    # Prepare the loss data for the current epoch
    loss_data = {
        'Epoch': epoch,
        'Total Loss': avg_total_loss,
        'Confidence Loss': avg_conf_loss,
        'Coord Loss': avg_loss_coord,
        'Dims Loss': avg_loss_dims
    }
    
    # Append the current epoch's loss data to the records
    loss_records.append(loss_data)
    
    # Convert the list of records to a DataFrame
    df = pd.DataFrame(loss_records)
    
    # Write the DataFrame to an Excel file (overwrite the file each time)
    df.to_excel(file_path, index=False)

def compute_loss_yolo_multiscale(predictions, targets, scales, balance=[1.0, 0.5, 0.25]):
    # Initialize the loss functions
    scale_weights = balance
    bce_loss = nn.BCELoss()  # Binary cross-entropy for confidence
    mse_loss = nn.MSELoss()  # Mean squared error for regression

    # Define lambda values as per YOLO design
    lambda_coord = 5   # Weight for bounding box coordinate loss = 5
    lambda_noobj = 0.5  # Weight for no-object confidence loss = 0.5
    
    total_loss, total_conf_loss, total_coord_loss, total_dims_loss = 0, 0, 0, 0
    
    # Loop through each scale
    for scale_idx in range(scales):
        # Extract predictions and targets for the current scale
        conf_preds = predictions['conf_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        assert torch.all((conf_preds >= 0) & (conf_preds <= 1)), "Invalid confidence predictions!"
        conf_targets = targets['conf_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        
        bbox_preds = predictions['bbox_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)
        bbox_targets = targets['bbox_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)
        
        # Masks for positive and negative examples
        pos_mask = conf_targets > 0  # Mask for positive examples (cells containing objects)
        neg_mask = conf_targets == 0  # Mask for negative examples (cells without objects)
        num_positive_examples = pos_mask.sum().float()
        
        
        # 1. Confidence Loss
        if num_positive_examples > 0:
            conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask])
        else:
            conf_loss_pos = torch.tensor(0.0, device=conf_preds.device)

        conf_loss_neg = lambda_noobj * bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])
        conf_loss = conf_loss_pos + conf_loss_neg
        
        # 2. Bounding Box Loss (for cells with objects only)
        if num_positive_examples > 0:
            bbox_preds_flat = bbox_preds.reshape(-1, bbox_preds.size(-1))  # Flatten for indexing
            bbox_targets_flat = bbox_targets.reshape(-1, bbox_targets.size(-1))  # Flatten for indexing
            pos_mask_flat = pos_mask.reshape(-1)  # Flatten mask
            
            pred_centers = bbox_preds_flat[pos_mask_flat, :3]  # Predicted center coordinates
            target_centers = bbox_targets_flat[pos_mask_flat, :3]  # Ground truth centers
            
            pred_dims = bbox_preds_flat[pos_mask_flat, 3:]  # Predicted dimensions
            target_dims = bbox_targets_flat[pos_mask_flat, 3:]  # Ground truth dimensions
            
            # Coordinate loss
            loss_coord = lambda_coord * mse_loss(pred_centers, target_centers)
            
            # Dimension loss (square root to avoid over-penalizing large dimensions)
            loss_dims = lambda_coord * mse_loss(torch.sqrt(pred_dims), torch.sqrt(target_dims))
            
            # Total regression loss
            reg_loss = loss_coord + loss_dims
        else:
            reg_loss = torch.tensor(0.0, device=conf_loss.device)
            loss_coord = torch.tensor(0.0, device=conf_loss.device)
            loss_dims = torch.tensor(0.0, device=conf_loss.device)

        # 3. Accumulate total losses across all scales
        scale_loss = scale_weights[scale_idx] * (conf_loss + reg_loss)
        # 4. Accumulate total losses across all scales
        total_loss += scale_loss
        total_conf_loss += scale_weights[scale_idx] * conf_loss
        total_coord_loss += scale_weights[scale_idx] * loss_coord
        total_dims_loss += scale_weights[scale_idx] * loss_dims

    # Normalize the total loss by the number of positive examples
    if num_positive_examples > 0:
        total_loss = total_loss / num_positive_examples
        total_conf_loss = total_conf_loss / num_positive_examples
        total_coord_loss = total_coord_loss / num_positive_examples
        total_dims_loss = total_dims_loss / num_positive_examples
    
    return total_loss, total_conf_loss, total_coord_loss, total_dims_loss


class AdaptiveLossScaler:
    def __init__(self, initial_weights, alpha=0.1, device="cpu"):
        self.weights = torch.tensor(initial_weights, device=device, requires_grad=False)
        self.alpha = alpha
        self.prev_losses = torch.zeros_like(self.weights)

    def update(self, current_losses):
        # Ensure current_losses and prev_losses are on the same device
        current_losses = current_losses.to(self.prev_losses.device)
        loss_variances = torch.abs(current_losses - self.prev_losses)
        scaling_factors = 1 / (loss_variances + 1e-8)  # Avoid division by zero
        self.weights = self.alpha * scaling_factors + (1 - self.alpha) * self.weights
        self.prev_losses = current_losses.detach()

    def get_weights(self):
        return self.weights

def compute_loss_yolo_multiscale_adaptive(predictions, targets, scales, balance=[1.0, 1.0, 1.0],  device="cpu"):
    # Initialize the loss functions
    scale_weights = balance
    bce_loss = nn.BCELoss()  # Binary cross-entropy for confidence
    mse_loss = nn.MSELoss()  # Mean squared error for regression

    # Adaptive loss scaler for dynamic lambda values
    loss_scaler = AdaptiveLossScaler(initial_weights=[5.0, 0.5], device=device)  # Initial lambdas: [lambda_coord, lambda_noobj]
    
    total_loss, total_conf_loss, total_coord_loss, total_dims_loss = 0, 0, 0, 0
    
    # Loop through each scale
    for scale_idx in range(scales):
        # Extract predictions and targets for the current scale
        conf_preds = predictions['conf_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        conf_targets = targets['conf_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        
        bbox_preds = predictions['bbox_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)
        bbox_targets = targets['bbox_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)
        
        # Masks for positive and negative examples
        pos_mask = conf_targets > 0  # Mask for positive examples (cells containing objects)
        neg_mask = conf_targets == 0  # Mask for negative examples (cells without objects)
        num_positive_examples = pos_mask.sum().float()
        
        # 1. Confidence Loss
        conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask]) if num_positive_examples > 0 else torch.tensor(0.0, device=conf_preds.device)
        conf_loss_neg = loss_scaler.get_weights()[1] * bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])
        conf_loss = conf_loss_pos + conf_loss_neg
        
        # 2. Bounding Box Loss (for cells with objects only)
        if num_positive_examples > 0:
            bbox_preds_flat = bbox_preds.reshape(-1, bbox_preds.size(-1))  # Flatten for indexing
            bbox_targets_flat = bbox_targets.reshape(-1, bbox_targets.size(-1))  # Flatten for indexing
            pos_mask_flat = pos_mask.reshape(-1)  # Flatten mask
            
            pred_centers = bbox_preds_flat[pos_mask_flat, :3]  # Predicted center coordinates
            target_centers = bbox_targets_flat[pos_mask_flat, :3]  # Ground truth centers
            
            pred_dims = bbox_preds_flat[pos_mask_flat, 3:]  # Predicted dimensions
            target_dims = bbox_targets_flat[pos_mask_flat, 3:]  # Ground truth dimensions
            
            # Coordinate loss
            loss_coord = loss_scaler.get_weights()[0] * mse_loss(pred_centers, target_centers)
            
            # Dimension loss (square root to avoid over-penalizing large dimensions)
            loss_dims = loss_scaler.get_weights()[0] * mse_loss(torch.sqrt(pred_dims), torch.sqrt(target_dims))
            
            reg_loss = loss_coord + loss_dims
        else:
            reg_loss = torch.tensor(0.0, device=conf_loss.device)
            loss_coord = torch.tensor(0.0, device=conf_loss.device)
            loss_dims = torch.tensor(0.0, device=conf_loss.device)

        # 3. Accumulate total losses across all scales
        scale_loss = scale_weights[scale_idx] * (conf_loss + reg_loss)
        total_loss += scale_loss
        total_conf_loss += scale_weights[scale_idx] * conf_loss
        total_coord_loss += scale_weights[scale_idx] * loss_coord
        total_dims_loss += scale_weights[scale_idx] * loss_dims

    # Normalize the total loss by the number of positive examples
    if num_positive_examples > 0:
        total_loss /= num_positive_examples
        total_conf_loss /= num_positive_examples
        total_coord_loss /= num_positive_examples
        total_dims_loss /= num_positive_examples

    # Update adaptive loss scaler with the current losses
    current_losses = torch.tensor([total_coord_loss, total_conf_loss], device=total_loss.device)
    loss_scaler.update(current_losses)
    
    return total_loss, total_conf_loss, total_coord_loss, total_dims_loss



def compute_loss_centroid_priority(predictions, targets, scales, balance=[1.0, 0.5, 0.25], 
                                   lambda_center=10, lambda_dim=1, lambda_conf=1, lambda_noobj=0.5):
    """
    Compute a loss focused on centroid localization while relaxing bounding box dimension predictions.

    Args:
        predictions (dict): Contains 'conf_preds' and 'bbox_preds' for each scale.
        targets (dict): Contains 'conf_targets' and 'bbox_targets' for each scale.
        scales (int): Number of scales used in detection.
        balance (list): Balancing weights for each scale.
        lambda_center (float): Weight for centroid prediction loss.
        lambda_dim (float): Weight for bounding box dimension loss.
        lambda_conf (float): Weight for confidence loss.
        lambda_noobj (float): Weight for confidence loss on negative examples.

    Returns:
        tuple: Total loss, confidence loss, centroid loss, and dimension loss.
    """
    # Loss functions
    bce_loss = nn.BCELoss()  # Binary cross-entropy for confidence
    mse_loss = nn.MSELoss()  # Mean squared error for centroid and dimension regression

    # Initialize total losses
    total_loss, total_conf_loss, total_center_loss, total_dim_loss = 0, 0, 0, 0

    # Loop through each scale
    for scale_idx in range(scales):
        # Extract predictions and targets for the current scale
        conf_preds = predictions['conf_preds'][scale_idx]  # Confidence predictions
        conf_targets = targets['conf_targets'][scale_idx]  # Confidence ground truths
        bbox_preds = predictions['bbox_preds'][scale_idx]  # Predicted bounding boxes
        bbox_targets = targets['bbox_targets'][scale_idx]  # Ground truth bounding boxes

        # Masks for positive and negative examples
        pos_mask = conf_targets > 0  # Positive examples (cells with objects)
        neg_mask = conf_targets == 0  # Negative examples (cells without objects)
        num_positive_examples = pos_mask.sum().float()

        # Ensure mask shapes align with the tensors being indexed
        pos_mask = pos_mask.squeeze(-1)  # Remove the last singleton dimension (shape: [4, 12, 12, 12])

        # 1. Confidence Loss
        if num_positive_examples > 0:
            conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask])
        else:
            conf_loss_pos = torch.tensor(0.0, device=conf_preds.device)
        
        conf_loss_neg = lambda_noobj * bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])
        conf_loss = lambda_conf * (conf_loss_pos + conf_loss_neg)

        # 2. Centroid Loss (x, y, z)
        pred_centroids = bbox_preds[..., :3]
        target_centroids = bbox_targets[..., :3]
        if num_positive_examples > 0:
            center_loss = lambda_center * mse_loss(pred_centroids[pos_mask], target_centroids[pos_mask])
        else:
            center_loss = torch.tensor(0.0, device=conf_preds.device)

        # 3. Dimension Loss (dx, dy, dz)
        pred_dims = bbox_preds[..., 3:]
        target_dims = bbox_targets[..., 3:]
        if num_positive_examples > 0:
            dim_loss = lambda_dim * mse_loss(pred_dims[pos_mask], target_dims[pos_mask])
        else:
            dim_loss = torch.tensor(0.0, device=conf_preds.device)

        # 4. Scale Weighted Loss
        scale_loss = balance[scale_idx] * (conf_loss + center_loss + dim_loss)
        total_loss += scale_loss
        total_conf_loss += balance[scale_idx] * conf_loss
        total_center_loss += balance[scale_idx] * center_loss
        total_dim_loss += balance[scale_idx] * dim_loss

    # Normalize the total loss by the number of positive examples (to avoid bias from scale imbalance)
    if num_positive_examples > 0:
        total_loss /= num_positive_examples
        total_conf_loss /= num_positive_examples
        total_center_loss /= num_positive_examples
        total_dim_loss /= num_positive_examples

    return total_loss, total_conf_loss, total_center_loss, total_dim_loss



def compute_loss_yolo_multiscale_hard_mining(predictions, targets, scales, balance=[1.0, 0.5, 0.25], neg_ratio=3.0):
    """
    Compute YOLO multi-scale loss with hard negative mining.

    Args:
        predictions: Dictionary containing predicted confidence and bounding boxes.
        targets: Dictionary containing ground truth confidence and bounding boxes.
        scales: Number of scales to compute the loss for.
        balance: Balance weights for different scales.
        neg_ratio: Ratio of hard negatives to positive examples.

    Returns:
        total_loss, total_conf_loss, total_coord_loss, total_dims_loss
    """
    scale_weights = balance

    # Initialize the loss functions
    bce_loss = nn.BCELoss(reduction='none')  # Binary cross-entropy for confidence (no reduction for per-sample loss)
    mse_loss = nn.MSELoss()  # Mean squared error for regression

    # Define lambda values as per YOLO design
    lambda_coord = 5   # Weight for bounding box coordinate loss = 5
    lambda_noobj = 0.5  # Weight for no-object confidence loss = 0.5

    total_loss, total_conf_loss, total_coord_loss, total_dims_loss = 0, 0, 0, 0

    # Loop through each scale
    for scale_idx in range(scales):
        # Extract predictions and targets for the current scale
        conf_preds = predictions['conf_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)
        assert torch.all((conf_preds >= 0) & (conf_preds <= 1)), "Invalid confidence predictions!"
        conf_targets = targets['conf_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 1)

        bbox_preds = predictions['bbox_preds'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)
        bbox_targets = targets['bbox_targets'][scale_idx]  # (batch_size, grid_size, grid_size, grid_size, 6)

        # Masks for positive and negative examples
        pos_mask = conf_targets > 0  # Mask for positive examples (cells containing objects)
        neg_mask = conf_targets == 0  # Mask for negative examples (cells without objects)
        num_positive_examples = pos_mask.sum().float()
        # print(num_positive_examples)
        # 1. Confidence Loss (Hard Negative Mining)
        if num_positive_examples > 0:
            conf_loss_pos = bce_loss(conf_preds[pos_mask], conf_targets[pos_mask]).mean()
        else:
            conf_loss_pos = torch.tensor(0.0, device=conf_preds.device)

        if neg_mask.sum() > 0 and num_positive_examples > 0:
            # Compute loss for all negatives
            neg_losses = bce_loss(conf_preds[neg_mask], conf_targets[neg_mask])

            # Sort negatives by their predicted confidence (hardest negatives first)
            _, neg_indices = torch.topk(conf_preds[neg_mask].squeeze(-1), k=min(int(neg_ratio * num_positive_examples), neg_mask.sum()), largest=True)

            # Select the hardest negatives
            hard_neg_losses = neg_losses[neg_indices]
            conf_loss_neg = lambda_noobj * hard_neg_losses.mean()
        else:
            conf_loss_neg = torch.tensor(0.0, device=conf_preds.device, requires_grad=True)

        conf_loss = conf_loss_pos + conf_loss_neg

        # 2. Bounding Box Loss (for cells with objects only)
        if num_positive_examples > 0:
            bbox_preds_flat = bbox_preds.reshape(-1, bbox_preds.size(-1))  # Flatten for indexing
            bbox_targets_flat = bbox_targets.reshape(-1, bbox_targets.size(-1))  # Flatten for indexing
            pos_mask_flat = pos_mask.reshape(-1)  # Flatten mask

            pred_centers = bbox_preds_flat[pos_mask_flat, :3]  # Predicted center coordinates
            target_centers = bbox_targets_flat[pos_mask_flat, :3]  # Ground truth centers

            pred_dims = bbox_preds_flat[pos_mask_flat, 3:]  # Predicted dimensions
            target_dims = bbox_targets_flat[pos_mask_flat, 3:]  # Ground truth dimensions

            # Coordinate loss
            loss_coord = lambda_coord * mse_loss(pred_centers, target_centers)

            # Dimension loss (square root to avoid over-penalizing large dimensions)
            loss_dims = lambda_coord * mse_loss(torch.sqrt(pred_dims), torch.sqrt(target_dims))

            # Total regression loss
            reg_loss = loss_coord + loss_dims
        else:
            reg_loss = torch.tensor(0.0, device=conf_preds.device, requires_grad=True)
            loss_coord = torch.tensor(0.0, device=conf_preds.device, requires_grad=True)
            loss_dims = torch.tensor(0.0, device=conf_preds.device, requires_grad=True)

        # 3. Accumulate total losses across all scales
        scale_loss = scale_weights[scale_idx] * (conf_loss + reg_loss)
        total_loss += scale_loss
        total_conf_loss += scale_weights[scale_idx] * conf_loss
        total_coord_loss += scale_weights[scale_idx] * loss_coord
        total_dims_loss += scale_weights[scale_idx] * loss_dims

    # Normalize the total loss by the number of positive examples
    if num_positive_examples > 0:
        total_loss = total_loss / num_positive_examples
        total_conf_loss = total_conf_loss / num_positive_examples
        total_coord_loss = total_coord_loss / num_positive_examples
        total_dims_loss = total_dims_loss / num_positive_examples

    return total_loss, total_conf_loss, total_coord_loss, total_dims_loss
