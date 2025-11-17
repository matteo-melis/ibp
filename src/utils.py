import os
import torchvision
from torch.utils.data import DataLoader, TensorDataset

MNIST_BATCH_SIZE = 100 # batch_size as outlined in Appendix A, IBP paper (arXiv:1810.12715)

def build_linear_scheduler(current_step: int, warmup_steps: int, rampup_steps: int, training_eps: float, target_kappa: float = 0.5, blend_fn: str = 'linear') -> tuple[float, float]:
    '''Basic linear scheduler to compute correct values of kappa and epsilon during rampup phase of training.'''
    kappa, eps = 1.0, 0.0
    if current_step <= warmup_steps:
        return kappa, eps
    
    if current_step == warmup_steps + 1:
        print(f"{warmup_steps} warm up steps complete, beginning ramp up stage")

    if current_step <= warmup_steps + rampup_steps:
        ramp_slope = (current_step - warmup_steps) / rampup_steps
        if blend_fn == 'smoothstep':
            ramp_slope = smoothstep(ramp_slope)
        eps = ramp_slope * training_eps
        kappa = 1.0 - ramp_slope * (1.0 - target_kappa)
        if current_step == warmup_steps + rampup_steps:
            print(f"{rampup_steps} ramp up steps complete! Final values are: epsilon = {eps}, kappa = {kappa}")

        return kappa, eps
    
    return target_kappa, training_eps

def smoothstep(p: float) -> float:
    '''Standard smoothstep function g(p) = 3p^2 - 2p^3 for smooth transition between states'''
    return 3. * (p**2) - 2. * (p**3)

def data_loader_MNIST():
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    mnist_dir = os.path.join(ROOT_DIR, "data")
    mnist_train = torchvision.datasets.MNIST(mnist_dir, train=True)
    train_loader = DataLoader(
        TensorDataset(mnist_train.data.unsqueeze(1).float()/255, mnist_train.targets), # unsqueeze(1) so we have [batch, 1, channel, height] for CNN
        batch_size=100,
        shuffle=True #TODO: Should I be shuffling here? Does it matter?
    )
    mnist_test = torchvision.datasets.MNIST(mnist_dir, train=False)
    test_loader = DataLoader(
        TensorDataset(mnist_test.data.unsqueeze(1).float()/255, mnist_test.targets), # unsqueeze(1) so we have [batch, 1, channel, height] for CNN
    )
    return train_loader, test_loader