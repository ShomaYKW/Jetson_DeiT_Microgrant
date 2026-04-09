import torch

from models.deit import get_deit_small_model, get_deit_base_model
from conversion.conversion import convert_to_onnx
from train.train import run_training
from datasets.CIFAR10 import get_loaders_CIFAR10
from datasets.CIFAR100 import get_loaders_CIFAR100



def main():
    
    device = torch.device ('cuda' if torch.cuda.is_available() else 'cpu')

    deit_small_model = get_deit_small_model()
    input_shape_ImageNet = [1,3,224,224]
    ONNX_PATH = "Jetson_DeiT/Saved_Model/deit_small_model.onnx"
    convert_to_onnx(deit_small_model, ONNX_PATH, input_shape_ImageNet, device)
    print("imagenet trained small deit saved as onnx")

    deit_base_model= get_deit_base_model()

    ONNX_PATH = "Jetson_DeiT/Saved_Model/deit_base_model.onnx"
    convert_to_onnx(deit_base_model, ONNX_PATH, input_shape_ImageNet, device)
    print("imagenet trained base deit saved as onnx")



    """
    train_loader_CIFAR10, test_loader_CIFAR10 = get_loaders_CIFAR10()
    train_loader_CIFAR100, test_loader_CIFAR100 = get_loaders_CIFAR100()
    deit_model_CIFAR100 = get_deit_model()

    CHECKPOINT_PATH = "Jetson_DeiT_Small/Checkpoints/deit_model_CIFAR10.pth"
    run_training(train_loader_CIFAR100, test_loader_CIFAR100, deit_model_CIFAR100, num_epochs=10) 
    torch.save(deit_model_CIFAR100.state_dict(), CHECKPOINT_PATH)
    print("CIFAR100 model trained and saved")

    input_shape_CIFAR = [1,3,32,32]
    ONNX_PATH = "Jetson_DeiT_Small/Saved_Model/deit_model_CIAFAR100.onnx"
    convert_to_onnx(deit_model_CIFAR100, ONNX_PATH, input_shape_CIFAR, device)
    print("CIFAR10 trained deit saved as onnx")
    """
                    

if __name__ == "__main__":
    main()