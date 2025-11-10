import os
from src.train import train_mnist, test_mnist
from src import IBPSmallCNN
import torch

torch.manual_seed(42)
untrained_std_acc, untrained_ver_acc = test_mnist(IBPSmallCNN())

trained_model = train_mnist()
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(ROOT_DIR, "models", "mnist_small_cnn_100_epochs_eps_04.pth")
torch.save(trained_model.state_dict(), save_path)
print(f"Model saved to {save_path}")
std_acc, ver_acc = test_mnist(trained_model)

print(f"Untrained clean accuracy: {untrained_std_acc}, Untrained verified accuracy: {untrained_ver_acc}.")
print(f"Trained clean accuracy: {std_acc}, Trained verified accuracy: {ver_acc}.")