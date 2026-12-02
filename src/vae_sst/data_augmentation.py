import numpy as np
import torch


########################################################################
### GAUSSIAN NOSIE:
########################################################################

def add_gaussian_noise(x,fraction,noise_sigma):
    bs = x.shape[0]
    bs_idx = torch.randperm(bs)[:int(fraction*bs)]
    x[bs_idx] += noise_sigma*torch.randn_like(x[bs_idx])
    return x


########################################################################
### RANDOM RECTANGULAR MASKING:
########################################################################

def add_random_masking(x,fraction, x_size,y_size, num_masks, mask_value=0.0):
    bs = x.shape[0]
    bs_idx = torch.randperm(bs)[:int(fraction*bs)]
    for i in bs_idx:
        x_idx = np.random.randint(0,180-x_size, size=num_masks)
        y_idx = np.random.randint(low=0, high=360-y_size, size=num_masks)
        for j,k in zip(x_idx,y_idx):
            x[i,:,j:j+x_size,k:k+y_size] = mask_value
    return x