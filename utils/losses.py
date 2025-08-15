import torch.nn.functional as F

def reconstruction_loss(recon, target):
    return F.mse_loss(recon, target)

def auxiliary_loss(pred, target):
    return F.mse_loss(pred, target)