import torch
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from . import IBPSmallCNN, IBPLoss, build_linear_scheduler, data_loader_MNIST

# parameters across all datasets as in the original paper appendix A
GLOBAL_PARAMS = {
    "lr_decay_steps": [15000, 25000],
    "adam_lr": 1e-3,
    "adam_decay": 0.1, #10x decay
    "target_eps": 0.3 * 1.1, # they test values between [0, 0.45]
    "target_kappa": 0.5 # can also be 0, they use result of which ever performs better
}

MNIST_PARAMS = {
    "epochs": 100,
    "batch_size": 100,      
    "total_steps": 60000,
    "warmup_steps": 2000,
    "rampup_steps": 10000,
}


def train_mnist():
    train_data, train_labels = data_loader_MNIST() #TODO: Should I be shuffling data here?
    train_data = train_data.unsqueeze(0)  # Add channel dimension for cnn [1, 28, 28]
    
    model = IBPSmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=GLOBAL_PARAMS["adam_lr"])
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=GLOBAL_PARAMS["lr_decay_steps"], 
        gamma=GLOBAL_PARAMS["adam_decay"]
    )
    loss_fn = IBPLoss()
    
    global_step = 0
    for epoch in range(MNIST_PARAMS['epochs']):
        for i, data in enumerate(tqdm(train_data, desc=f"Epoch {epoch}")):
            labels = train_labels[i]
            kappa, eps = build_linear_scheduler(
                global_step,
                MNIST_PARAMS['warmup_steps'],
                MNIST_PARAMS['rampup_steps'],
                GLOBAL_PARAMS['target_eps'],
                GLOBAL_PARAMS['target_kappa']
            )
            
            optimizer.zero_grad()
            loss = loss_fn(model, data, labels, eps, kappa)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            
            global_step += 1
        
        print(f"Epoch {epoch} complete")
    
    return model

if __name__ == '__main__':
    model = train_mnist()