import os
from src import train_mnist, test_mnist, IBPSmallCNN, IBPMedCNN, IBPLargeCNN, IBPLoss, ExpressiveLoss
import torch
import argparse

# parameters across all datasets as in the original paper appendix A
MNIST_PARAMS = {
    "lr_decay_steps": [15000, 25000],
    "adam_lr": 1e-3,
    "adam_decay": 0.1,
    "epochs": 100,
    "batch_size": 100,
    "warmup_steps": 2_000,
    "rampup_steps": 10_000, 
    "target_eps": 0.3,
    "training_eps": 0.4, # purposely set higher to improve generalisation
    "target_kappa": 0.5 # can also be 0, they use result of which ever performs better
}

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_TYPE_MAP = {"small": IBPSmallCNN(), "medium": IBPMedCNN(), "large": IBPLargeCNN()}
LOSS_TYPE_MAP = {"IBP": IBPLoss(), "MTL": ExpressiveLoss()}

parser = argparse.ArgumentParser(description="Training IBP Small CNN on MNIST")
parser.add_argument("--lr_decay_steps", type=int, default=MNIST_PARAMS["lr_decay_steps"], help="Number of training epochs")
parser.add_argument("--adam_lr", type=int, default=MNIST_PARAMS["adam_lr"], help="Number of training epochs")
parser.add_argument("--adam_decay", type=int, default=MNIST_PARAMS["adam_decay"], help="Number of training epochs")
parser.add_argument("--epochs", type=int, default=MNIST_PARAMS["epochs"], help="Number of training epochs")
parser.add_argument("--batch_size", type=int, default=MNIST_PARAMS["batch_size"], help="Batch size for training")
parser.add_argument("--warmup_steps", type=int, default=MNIST_PARAMS["warmup_steps"], help="Number of warmup steps (i.e. standard training with eps=0)")
parser.add_argument("--rampup_steps", type=int, default=MNIST_PARAMS["rampup_steps"], help="Number of rampup steps (i.e. linear scheduling of eps and kappa)")
parser.add_argument("--training_eps", type=float, default=MNIST_PARAMS["training_eps"], help="IBP epsilon for robust training")
parser.add_argument("--target_kappa", type=float, default=MNIST_PARAMS["target_kappa"], help="IBP final kappa for robust training")
parser.add_argument("--target_eps", type=float, default=MNIST_PARAMS["target_eps"], help="IBP epsilon for robust evaluation")
parser.add_argument("--blend", type=str, default="linear", choices=["smoothstep", "linear"], help="The blending function for the scheduling of kappa and eps.")
parser.add_argument("--loss", type=str, default="IBP", choices=["IBP", "MTL"], help="The type of loss function used.")
parser.add_argument("--save_dir", type=str, default="models", help="Directory to save model checkpoints")
parser.add_argument("--save_name", type=str, required=True, help="Filename for saved pickle model (e.g. cnn_small_100_epoch)")
parser.add_argument("--model_type", type=str, default="small", choices=["small", "medium", "large"], help="IBP CNN trained model type")
parser.add_argument("--eval", type=bool, default=True, help="When True will run evaluation on the model after training")
args = parser.parse_args()

if not args.save_name.endswith(".pth"):
    args.save_name += ".pth"

model = MODEL_TYPE_MAP[args.model_type]
loss = LOSS_TYPE_MAP[args.loss]

print(f"Begin training {args.model_type} CNN with ε_train = {args.training_eps}, κ_target = {args.target_kappa}...")
trained_model = train_mnist(model, loss, cli_args=args)

SAVE_PATH = os.path.join(ROOT_DIR, args.save_dir, args.save_name)
torch.save(trained_model.state_dict(), SAVE_PATH)
print(f"Model saved to {SAVE_PATH}")

if args.eval:
    std_err, ver_err = test_mnist(trained_model, args.target_eps)
    print(f"Model evaluation - Nominal error rate: {std_err:.4f}, Verified error rate: {ver_err:.4f}")