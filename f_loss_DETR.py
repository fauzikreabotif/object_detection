from scipy.optimize import linear_sum_assignment

def box_l1_cost(pred_boxes, target_boxes):
    """
    Compute the L1 cost between each pair of predicted and ground truth boxes.
    pred_boxes: [Q, 6], target_boxes: [N, 6]
    Returns: [Q, N] cost matrix
    """
    cost = torch.cdist(pred_boxes, target_boxes, p=1)  # L1 distance
    return cost
def hungarian_matching(pred_boxes, target_boxes):
    """
    Use the Hungarian algorithm to match predicted boxes to ground truth boxes.
    Returns: list of matched indices (pred_idx, target_idx)
    """
    with torch.no_grad():
        cost_matrix = box_l1_cost(pred_boxes, target_boxes).cpu().numpy()
        pred_idx, target_idx = linear_sum_assignment(cost_matrix)
        return pred_idx, target_idx

import torch
import torch.nn as nn
import torch.nn.functional as F

def compute_loss_mednet_query(pred_confidence, pred_regression, targets, lambda_coord=5.0):
    """
    Args:
        pred_confidence: [B, Q, 1]
        pred_regression: [B, Q, 6] (cx, cy, cz, w, h, d)
        targets: List of dicts [{'boxes': Tensor[N, 6]}]
    
    Returns:
        total_loss, conf_loss, coord_loss, dims_loss
    """
    bce = nn.BCELoss()
    l1 = nn.L1Loss()
    
    batch_size = pred_confidence.size(0)
    total_conf_loss = 0.0
    total_coord_loss = 0.0
    total_dims_loss = 0.0
    total_matches = 0
    
    for b in range(batch_size):
        pred_conf = pred_confidence[b]  # [Q, 1]
        pred_bbox = pred_regression[b]  # [Q, 6]
        gt_boxes = targets[b]['boxes']  # [N, 6]
        num_gt = gt_boxes.shape[0]
        Q = pred_bbox.shape[0]
        
        # Prepare targets
        conf_target = torch.zeros(Q, 1, device=pred_bbox.device)
        bbox_target = torch.zeros(Q, 6, device=pred_bbox.device)
        
        if num_gt > 0:
            # Match queries to GT boxes using Hungarian algorithm
            pred_idx, gt_idx = hungarian_matching(pred_bbox, gt_boxes)
            
            # Set targets at matched positions
            conf_target[pred_idx] = 1.0
            bbox_target[pred_idx] = gt_boxes[gt_idx]
            
            # Compute regression losses only for matched indices
            coord_loss = l1(pred_bbox[pred_idx, :3], gt_boxes[gt_idx, :3])
            dims_loss = l1(pred_bbox[pred_idx, 3:], gt_boxes[gt_idx, 3:])
        else:
            coord_loss = torch.tensor(0.0, device=pred_bbox.device)
            dims_loss = torch.tensor(0.0, device=pred_bbox.device)
        
        conf_loss = bce(pred_conf, conf_target)
        
        total_conf_loss += conf_loss
        total_coord_loss += coord_loss
        total_dims_loss += dims_loss
        total_matches += max(1, num_gt)  # to avoid division by zero

    # Normalize by batch size or matched queries
    total_loss = (
        total_conf_loss +
        lambda_coord * (total_coord_loss + total_dims_loss)
    ) / batch_size
    
    return total_loss, total_conf_loss / batch_size, total_coord_loss / batch_size, total_dims_loss / batch_size
