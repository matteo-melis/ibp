import os
import torchvision
from torch.utils.data import DataLoader, TensorDataset

MNIST_BATCH_SIZE = 100 # batch_size as outlined in Appendix A, IBP paper (arXiv:1810.12715)

def build_linear_scheduler(current_step: int, warmup_steps: int, rampup_steps: int, target_eps: float, target_kappa: float = 0.5) -> tuple[float, float]:
    '''Basic linear scheduler to compute correct values of kappa and epsilon during rampup phase of training.'''
    kappa, eps = 1.0, 0.0
    if current_step <= warmup_steps:
        return kappa, eps
    
    target_eps *= 1.1 # in the paper they increase by 10% during training for better generalisation

    if current_step <= warmup_steps + rampup_steps:
        ramp_slope = (current_step - warmup_steps) / rampup_steps
        eps = ramp_slope * target_eps
        kappa = 1.0 - ramp_slope * (1.0 - target_kappa)
        return kappa, eps
    
    return target_kappa, target_eps

def data_loader_MNIST():
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mnist_dir = os.path.join(ROOT_DIR, "data")
    mnist = torchvision.datasets.MNIST(mnist_dir)
    train_loader = DataLoader(
        TensorDataset(mnist.data.unsqueeze(1).float(), mnist.targets), # unsqueeze(1) so we have [batch, 1, channel, height] for CNN
        batch_size=100,
        shuffle=True #TODO: Should I be shuffling here?
    )
    return train_loader