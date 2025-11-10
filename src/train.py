import torch
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm
from . import IBPSmallCNN, IBPLoss, build_linear_scheduler, data_loader_MNIST

# parameters across all datasets as in the original paper appendix A
GLOBAL_PARAMS = {
    "lr_decay_steps": [15000, 25000],
    "adam_lr": 1e-3,
    "adam_decay": 0.1, #10x decay
    "target_eps": 0.3, # they test values between [0, 0.45]
    "target_kappa": 0.5 # can also be 0, they use result of which ever performs better
}

MNIST_PARAMS = {
    "epochs": 100,
    "total_steps": 60_000,
    "warmup_steps": 2_000,
    "rampup_steps": 10_000,
}

MNIST_TRAIN_DATALOADER, MNIST_TEST_DATALOADER = data_loader_MNIST()

def train_mnist():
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
        for data, labels in tqdm(MNIST_TRAIN_DATALOADER, desc=f"Epoch {epoch}"):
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
        
        print(f"Epoch {epoch} complete: epsilon = {eps}, kappa = {kappa}")
    
    return model

@torch.no_grad()
def test_mnist(model):
    model.eval()
    total = 0
    std_correct = 0
    ver_correct = 0
    for data, labels in tqdm(MNIST_TEST_DATALOADER, desc="Testing"):
        total += labels.size(0)
        # clean acc
        logits = model.forward_clean(x=data)
        preds = logits.argmax(dim=1)
        std_correct += (preds == labels).sum().item()

        # verified acc
        lower = (data - GLOBAL_PARAMS['target_eps']).clamp(0,1)
        upper = (data + GLOBAL_PARAMS['target_eps']).clamp(0,1)
        logits_upper = model.forward(lower=lower, upper=upper, true_labels=labels) # [batch, classes]
        # Set the true class difference to a large negative number
        batch_indices = torch.arange(labels.size(0))
        logits_upper[batch_indices, labels] = -1e9
        # if all preds < 0, model is verified
        worst_case_diff = logits_upper.max(dim=1).values # take the max(pred_i - pred_true)
        ver_correct += (worst_case_diff < 0).sum().item()

    model.train()
    std_acc = std_correct / total
    ver_acc = ver_correct / total

    return std_acc, ver_acc

if __name__ == '__main__':
    model = train_mnist()
    results = test_mnist(model)
    print(results)
