import torch
import torch.onnx
import onnx
import os
import onnxsim

def convert_to_onnx(model, onnx_path, input_shape, device):
    
    model.eval()
    model.to(device)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    dummy_input = torch.randn(input_shape, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes=None,
    )
    print(f"PyTorch to ONNX complete: {onnx_path}")

    #onnx simplifier
    model_onnx = onnx.load(onnx_path)
    model_simplified, check = onnxsim.simplify(model_onnx)
    if check:
        onnx.save(model_simplified, onnx_path)
        print("ONNX graph simplified successfully.")
    else:
        print("simplification unsuccessful")

    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validated.")
