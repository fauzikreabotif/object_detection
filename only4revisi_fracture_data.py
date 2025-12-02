# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 07:55:11 2025

@author: rizki
"""

import json 
import numpy as np
import os
from os.path import join
from skimage import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt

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


datapath = r'D:\Fracture_dataset\PENGWIN'
list_ids = os.listdir(join(datapath,'train_images' ))[:50]
list_ids = [i[:-4] for i in list_ids ] 

fracs = []
for i, ids in enumerate(list_ids):
    # i=0; ids = list_ids[i]
    box = load_jsonnya(join(datapath, 'train_boxes', ids + '.json'))
    fracs.append(len(box))
    

