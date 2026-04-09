import torch
import timm
import torchvision.models as models


def get_deit_small_model(pretrained = True):   
    model = timm.create_model('deit_small_patch16_224', pretrained=True)
    model.eval()

    return model 

def get_deit_base_model(pretrained = True):  
    model = timm.create_model('vit_base_patch16_224', pretrained=True)
    model.eval()

    return model 

