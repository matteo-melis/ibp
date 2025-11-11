from src import test_mnist, IBPTinyMLP, IBPSmallCNN, IBPMedCNN, IBPLargeCNN
import argparse
import os
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_TYPE_MAP = {"tiny": IBPTinyMLP(), "small": IBPSmallCNN(), "medium": IBPMedCNN(), "large": IBPLargeCNN()}

parser = argparse.ArgumentParser(description="Evaluating trained model on MNIST")
parser.add_argument("--model_dir", type=str, default="models", help="IBP trained model path for evaluation")
parser.add_argument("--model_type", type=str, default="small", choices=["tiny", "small", "medium", "large"], help="IBP trained model type")
parser.add_argument("--model_name", type=str, required=True, help="Saved name of the IBP trained model")
parser.add_argument("--target_eps", type=float, required=True, help="IBP epsilon for robust evaluation")
args = parser.parse_args()

if not args.model_name.endswith(".pth"):
    args.model_name += ".pth"

MODEL_PATH = os.path.join(ROOT_DIR, args.model_dir, args.model_name)
state_dict = torch.load(MODEL_PATH)
model = MODEL_TYPE_MAP[args.model_type]
model.load_state_dict(torch.load(MODEL_PATH))

std_err, ver_err = test_mnist(model, args.target_eps)
print(f"Model evaluation - Nominal error rate: {std_err:.4f}, Verified error rate: {ver_err:.4f}")