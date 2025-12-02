# -*- coding: utf-8 -*-
"""
Created on Mon February 22 12:00:00 2021

@author: ynomura
"""
from datetime import datetime as dt
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import random as rn
from sklearn.metrics import roc_auc_score, roc_curve
from skimage import io
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR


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
        return out
    
def do_normalization(in_volume, in_range, out_range=[0.0, 1.0]):
    dst_volume = np.copy(in_volume)
    slope = (float(out_range[1]) - float(out_range[0]))\
            / (float(in_range[1]) - float(in_range[0]))
    dst_volume = (dst_volume.astype(np.float64) - float(in_range[0])) * slope \
                 + float(out_range[0])
    dst_volume[dst_volume < out_range[0]] = out_range[0]
    dst_volume[dst_volume > out_range[1]] = out_range[1]
    return dst_volume

def _augmentation_with_labels(org_data, org_labels, voi_size=32, 
                              augmentation_num=2, shift_max=4, 
                              do_rotation=True, shuffle=False):
    """
    Perform augmentation on 3D volumes and return augmented volumes with their labels.
    Avoids unnecessary memory copy and ensures dtype consistency.

    Parameters:
        org_data (np.ndarray): Original volumes, shape [N, C, D, H, W], any dtype
        org_labels (np.ndarray): Labels for the original volumes, shape [N], int
        voi_size (int): Size of VOI to extract
        augmentation_num (int): Number of augmentations per sample
        shift_max (int): Max voxel shift for random translation
        do_rotation (bool): Whether to apply random rotations
        shuffle (bool): Shuffle output volumes and labels

    Returns:
        x_aug (np.ndarray): Augmented volumes, shape [N*(1+augmentation_num), C, voi_size, voi_size, voi_size], dtype=float32
        y_aug (np.ndarray): Corresponding labels, shape [N*(1+augmentation_num)], dtype=int64
    """

    N, C, D, H, W = org_data.shape
    voi_per_sample = 1 + augmentation_num
    total_voi = N * voi_per_sample

    # Base offset for center cropping
    base_offset = np.array([(D - voi_size)//2, (H - voi_size)//2, (W - voi_size)//2], dtype=np.int32)
    shift_max = min(shift_max, base_offset.min())

    # Preallocate output arrays with consistent dtype
    x_aug = np.zeros((total_voi, C, voi_size, voi_size, voi_size), dtype=np.float32)
    y_aug = np.zeros(total_voi, dtype=np.int64)

    for n in range(total_voi):
        sample_idx = n // voi_per_sample
        voi_idx = n % voi_per_sample

        # No unnecessary copy, just view
        tmp_volume = org_data[sample_idx].astype(np.float32)  # ensure float32
        label = org_labels[sample_idx]

        # Compute random offset
        offset = base_offset.copy()
        if voi_idx != 0:
            offset += np.random.randint(-shift_max, shift_max+1, size=3)

        # Extract VOI
        x_aug[n] = tmp_volume[:,
                              offset[0]: offset[0]+voi_size,
                              offset[1]: offset[1]+voi_size,
                              offset[2]: offset[2]+voi_size]

        # Random rotations
        if voi_idx != 0 and do_rotation:
            rot_times = np.random.randint(0, 4, size=3)
            for c in range(C):
                x_aug[n, c] = np.rot90(x_aug[n, c], rot_times[0], axes=(1,0))
                x_aug[n, c] = np.rot90(x_aug[n, c], rot_times[1], axes=(2,0))
                x_aug[n, c] = np.rot90(x_aug[n, c], rot_times[2], axes=(2,1))

        y_aug[n] = label

    # Shuffle if requested
    if shuffle:
        perm = np.random.permutation(total_voi)
        x_aug = x_aug[perm]
        y_aug = y_aug[perm]

    return x_aug, y_aug


training_filename = r'\\192.168.10.21\home\Fracture_experiment\revisi_thesis\iso125\test1\classification_96_48\train_voi96_TP_FP.npz'
validation_filename = r'\\192.168.10.21\home\Fracture_experiment\revisi_thesis\iso125\test1\classification_96_48\val_voi96_TP_FP.npz'
output_path = r'\\192.168.10.21\home\Fracture_experiment\revisi_thesis\iso125\test1\classification_96_48'
learning_rate = 0.01
batch_size = 4
# opti = 'adam'
max_epoch_num = 100
gpus="0"
voi_size = 96
shift_max = 6
in_range = [1,1800]
out_range = [0,1]


if not os.path.isdir(output_path):
    os.makedirs(output_path)

# time_stamp = dt.now().strftime('%Y%m%d%H%M%S')
time_stamp = 'ukai'
log_file_name = output_path + "/loss_log_" + time_stamp + ".csv"
roc_file_name = output_path + "/validation_roc_model_best_" + time_stamp + ".png" 

# Validation data preparation
valid_data_tp=np.load(validation_filename)['TP']
valid_data_tp=do_normalization(valid_data_tp, in_range, out_range=out_range)
valid_data_fp=np.load(validation_filename)['FP']
valid_data_fp=do_normalization(valid_data_fp, in_range, out_range=out_range)

v_ = len(valid_data_tp)+len(valid_data_fp)
valid_label = np.zeros(v_); valid_label[:len(valid_data_tp)]=1
valid_data = np.concatenate((valid_data_tp, valid_data_fp), axis =0)
#add ch 
valid_data = valid_data[:,np.newaxis,:,:,:]
print("TP ratio in validation:", np.mean(valid_label))

aug_valid_data, aug_valid_label  = _augmentation_with_labels(valid_data, valid_label,
                                                        voi_size=voi_size, 
                                                        augmentation_num=0, 
                                                        shuffle=False,)
tensor_x_valid = torch.from_numpy(aug_valid_data)
tensor_y_valid = torch.from_numpy(aug_valid_label).long()

valid_dataset = torch.utils.data.TensorDataset(tensor_x_valid.type(torch.FloatTensor),
                                                tensor_y_valid)
valid_loader = torch.utils.data.DataLoader(valid_dataset,
                                            batch_size=1,
                                            shuffle=False, 
                                            )    
validation_data_size = len(valid_loader.dataset)

del aug_valid_data, valid_data, valid_data_fp, valid_data_tp

# Training data preparation 
training_tp_data =  np.load(training_filename)['TP']
training_tp_data= do_normalization(training_tp_data, in_range, out_range=out_range)
training_fp_data =  np.load(training_filename)['FP']
training_fp_data= do_normalization(training_fp_data, in_range, out_range=out_range)
#add ch 
training_tp_data = training_tp_data[:,np.newaxis,:,:,:]
training_fp_data = training_fp_data[:,np.newaxis,:,:,:]

training_fp_case_indices = False


# Fix seed
seed_num = 45678
os.environ['PYTHONHASHSEED'] = str(seed_num)
rn.seed(seed_num)
np.random.seed(seed_num)
torch.manual_seed(seed_num)
torch.backends.cudnn.deterministic = True

device = 'cuda:%s' % (gpus)



# load network
net = ResNet18(1,1)
#print(net)
model = net.to(device)

pos = (valid_label == 1).sum()
neg = (valid_label == 0).sum()
w = torch.tensor([1.0, neg / max(pos, 1)], device=device, dtype=torch.float32)
pos_weight = torch.tensor(neg / max(pos, 1), dtype=torch.float32, device=device)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
# criterion = nn.CrossEntropyLoss(weight=w)
# criterion = nn.CrossEntropyLoss()
criterion = nn.BCEWithLogitsLoss()
# criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


# Define the learning rate scheduler
schedule = True
if schedule:
    def lr_lambda(epoch):
        if epoch < 50: #50
            return 1.0  # Keep the learning rate as is (0.01)
        elif epoch < 75: #75
            return 0.001 / 0.01  # Reduce the learning rate to 0.001
        else:
            return 0.0001 / 0.01  # Reduce the learning rate to 0.0001

# Scheduler that uses the above lambda function
scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)



best_valid_loss = float('inf')
best_valid_auc = 0.0

for epoch in range(max_epoch_num):
    # epoch = 0
    # Create tensor for PyTorch
    # balancing data TP and FP
    # --- Randomly sample FP (same count as TP originals) ---
    num_fp_needed = training_tp_data.shape[0]
    # if training_fp_data.shape[0] >= num_fp_needed:
    selected_indices = np.random.choice(training_fp_data.shape[0], size=num_fp_needed, replace=False)
    sampled_fp_data = training_fp_data[selected_indices]
    
    
    
    # --- Concatenate TP and FP ---
    v_ = len(training_tp_data)+len(sampled_fp_data)
    train_label = np.zeros(v_); train_label[:len(training_tp_data)]=1
    train_data = np.concatenate((training_tp_data, sampled_fp_data), axis =0)
    
    del sampled_fp_data
    
    aug_train_data, aug_train_label  = _augmentation_with_labels(train_data, train_label,
                                                            voi_size=voi_size, 
                                                            augmentation_num=2, 
                                                            shift_max=shift_max, 
                                                            do_rotation=True,
                                                            shuffle=True,)

    tensor_x_train = torch.from_numpy(aug_train_data)
    tensor_y_train = torch.from_numpy(aug_train_label).long()

    # Create dataset
    training_dataset = torch.utils.data.TensorDataset(tensor_x_train.type(torch.FloatTensor),
                                                      tensor_y_train)
    training_loader = torch.utils.data.DataLoader(training_dataset,
                                                  batch_size=batch_size,
                                                  shuffle=True) 
    del aug_train_data
    
    training_loss = 0
    valid_loss = 0
    probabilities = np.zeros(validation_data_size)
    
    # --- Training ---
    model.train()
    training_loss = 0.0
    for batch_idx, (data, labels) in enumerate(training_loader):
        data, labels = data.to(device), labels.to(device)
    
        optimizer.zero_grad()                     # reset gradients
        outputs = model(data)                     # forward pass (logits)
        loss = criterion(outputs.view(-1), labels.float())  # compute BCE loss
        loss.backward()                           # backpropagation
    
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
        optimizer.step()                           # update weights
    
        training_loss += loss.item()
    
    avg_training_loss = training_loss / len(training_loader)
    
    scheduler.step()   # <--- learning rate scheduler at epoch end

    
    # --- Validation ---
    model.eval()
    valid_loss = 0.0
    valid_correct = 0
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, (data, labels) in enumerate(valid_loader):
            data, labels = data.to(device), labels.to(device)
            outputs = model(data)                    # logits
            probs = torch.sigmoid(outputs)[0]    # probabilities
            # Loss
            loss = criterion(outputs.view(-1), labels.float())
            valid_loss += loss.item()

            preds = (probs > 0.5).long().view(-1)
            labels_flat = labels.view(-1).long()
            
            valid_correct += preds.eq(labels_flat).sum().item()

            all_probs.extend(probs.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_valid_loss = valid_loss / len(valid_loader)
    valid_accuracy = valid_correct / len(valid_loader.dataset)
    
    # Convert lists to numpy arrays before ROC
    all_probs_np = np.array(all_probs)
    all_labels_np = np.array(all_labels)
    
    saved_str = ""
    if avg_valid_loss < best_valid_loss:
        best_valid_loss = avg_valid_loss
        model_file_name = output_path + f"/model_best_{time_stamp}.pth"
        torch.save(model.state_dict(), model_file_name)
        auc = roc_auc_score(all_labels_np, all_probs_np)
        print("ROC AUC:", auc)
        saved_str = " ==> model saved"

    print(f"epoch {epoch+1}: training_loss:{avg_training_loss:.4f} "
          f"validation_loss:{avg_valid_loss:.4f} validation_accuracy={100*valid_accuracy:.3f}{saved_str}")

    with open(log_file_name, "a") as fp:
        fp.write(f"{epoch+1},{avg_training_loss},{avg_valid_loss}\n")

# --- Save final model ---
model_file_name = output_path + f"/model_{epoch+1}epoch_{time_stamp}.pth"
torch.save(model.state_dict(), model_file_name)

# --- Plot learning curve ---
learning_curve_file_name = output_path + f"/learning_curve_{time_stamp}.png"
loss_data = pd.read_csv(log_file_name, header=None)
plt.plot(loss_data.iloc[:, 0], loss_data.iloc[:, 1], 'C0', linewidth=2.0, label='training loss')
plt.plot(loss_data.iloc[:, 0], loss_data.iloc[:, 2], 'C1', linewidth=2.0, label='validation loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.savefig(learning_curve_file_name)
plt.close()


fpr, tpr, thresholds = roc_curve(all_labels_np, all_probs_np)
import matplotlib.pyplot as plt

plt.figure()
plt.plot(fpr, tpr, color='blue', lw=2, label=f'ROC curve (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], color='grey', lw=1, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend(loc="lower right")
plt.grid(True)
plt.show()