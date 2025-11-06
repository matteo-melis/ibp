import torch
from . import IBPBasicMLPNetwork, IBPLoss, build_linear_scheduler, data_loader_MNIST

# parameters across all datasets as in the original paper appendix A
GLOBAL_PARAMS = {
    "lr_decay_steps": [15000, 25000],
    "adam_lr": 10e-3,
    "adam_decay": 0.1, #10x decay
    "target_eps": 0.3, # they test values between [0, 0.45]
    "target_kappa": 0.5 # can also be 0, they use result of which ever performs better
}

def train_MNIST():
    # MNIST specific parameters as in the original paper appendix A
    MNIST_PARAMS = {
        "epochs": 100,
        "batch_size": 100,      
        "total_steps":60000,
        "warmup_steps": 2000,
        "rampup_steps": 10000,
    }

    model = IBPBasicMLPNetwork() # TODO: this should be a CNN as outlined in the paper
    optimizer = torch.optim.Adam(model.parameters(), lr=GLOBAL_PARAMS["adam_lr"])
    loss_fn = IBPLoss()
    train_data, train_labels = data_loader_MNIST()
    # assert (len(train_labels) / MNIST_PARAMS["batch_size"]) * MNIST_PARAMS["epochs"] ==  MNIST_PARAMS["total_steps"]

    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=GLOBAL_PARAMS["lr_decay_steps"], gamma=GLOBAL_PARAMS["adam_decay"]
    )
    return train_data, train_labels

    # TODO: Implement full training loop here