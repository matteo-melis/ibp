import torch
from tqdm import tqdm
from . import IBPSmallCNN, IBPLoss, build_linear_scheduler, data_loader_MNIST

MNIST_TRAIN_DATALOADER, MNIST_TEST_DATALOADER = data_loader_MNIST()

def train_mnist(cli_args, verbose=True):
    model = IBPSmallCNN()
    optimizer = torch.optim.Adam(model.parameters(), lr=cli_args.adam_lr)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=cli_args.lr_decay_steps, 
        gamma=cli_args.adam_decay
    )
    loss_fn = IBPLoss()
    
    global_step = 0
    for epoch in range(cli_args.epochs):
        for data, labels in tqdm(MNIST_TRAIN_DATALOADER, desc=f"Epoch {epoch}", disable=verbose):
            kappa, eps = build_linear_scheduler(
                global_step,
                cli_args.warmup_steps,
                cli_args.rampup_steps,
                cli_args.training_eps,
                cli_args.target_kappa
            )
            
            optimizer.zero_grad()
            loss = loss_fn(model, data, labels, eps, kappa)
            loss.backward()
            optimizer.step()
            lr_scheduler.step()
            
            global_step += 1
        
        if epoch % 5 == 0 and verbose:
            std_acc, ver_acc = test_mnist(model, cli_args.target_eps)
            print(f"Epoch {epoch} evaluation - Standard error rate: {std_acc:.4f}, Verified error rate: {ver_acc:.4f}, Epsilon = {eps}, Kappa = {kappa}")
        elif verbose:
            print(f"Epoch {epoch} complete: epsilon = {eps}, kappa = {kappa}")
    
    return model

@torch.no_grad()
def test_mnist(model, target_eps):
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
        lower = (data - target_eps).clamp(0,1)
        upper = (data + target_eps).clamp(0,1)
        logits_upper = model.forward(lower=lower, upper=upper, true_labels=labels) # [batch, classes]

        # set the true class difference to a large negative number
        batch_indices = torch.arange(labels.size(0))
        logits_upper_eval = logits_upper.clone()
        logits_upper_eval[batch_indices, labels] = -1e9

        # if all preds < 0, model is verified
        worst_case_diff = logits_upper_eval.max(dim=1).values # take the max(pred_i - pred_true)
        ver_correct += (worst_case_diff < 0).sum().item()

    model.train()
    std_err = 1 - (std_correct / total)
    ver_err = 1 - (ver_correct / total)

    return std_err, ver_err