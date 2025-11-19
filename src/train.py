import torch
import torch.nn as nn
from tqdm import tqdm
from src.loss import IBPLoss, AdversarialLoss
from src.utils import build_linear_scheduler, data_loader_MNIST

MNIST_TRAIN_DATALOADER, MNIST_TEST_DATALOADER = data_loader_MNIST()

def train_mnist(model, loss_fn, cli_args, verbose=True):
    '''
    Trains CNN model on the MNIST dataset in the same way as in (arXiv:1810.12715)
    '''
    optimizer = torch.optim.Adam(model.parameters(), lr=cli_args.adam_lr)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, 
        milestones=cli_args.lr_decay_steps, 
        gamma=cli_args.adam_decay
    )
    
    global_step = 0
    for epoch in range(cli_args.epochs):
        for data, labels in tqdm(MNIST_TRAIN_DATALOADER, desc=f"Epoch {epoch}", disable = not verbose):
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
    '''
    Test model against MNIST dataset returning standard and verified error rates
    '''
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

def train_simple_ibp(model, X_clean, y_labels, train_eps, target_kappa, warmup_steps=15, rampup_steps=25, epochs=100, verbose=True):
    '''
    A simple reusable trainer for IBP models on small datasets
    '''
    X_clean = X_clean.squeeze()
    y_labels = y_labels.squeeze()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = IBPLoss()
    model.train()

    step = 0
    pbar = tqdm(range(epochs), desc="Training", disable=not verbose)
    for i in pbar:
        kappa, eps = build_linear_scheduler(
                step,
                warmup_steps,
                rampup_steps,
                train_eps,
                target_kappa
            )
        optimizer.zero_grad()
        loss = loss_fn(model, X_clean, y_labels, eps, kappa)
        loss.backward()
        optimizer.step()
        step += 1

        if i % 20 == 0:
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    if verbose:
        print(f"Training complete. Final Loss: {loss.item():.4f}")

    return model

def train_adversarial(model, X_clean, y_labels, epochs=100, train_eps=0.08, n_steps=7, step_ratio=0.25, verbose=True):
    X_clean = X_clean.squeeze()
    y_labels = y_labels.squeeze()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_criterion = AdversarialLoss(model=model, n_steps=n_steps, step_ratio=step_ratio)

    step = 0
    pbar = tqdm(range(epochs), desc="Training", disable=not verbose)
    for i in pbar:
        optimizer.zero_grad()
        loss = loss_criterion.forward(X_clean, y_labels, train_eps)
        loss.backward()
        optimizer.step()
        step += 1

        if i % 20 == 0:
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    if verbose:
        print(f"Training complete. Final Loss: {loss.item():.4f}")

    return model

def train_standard(model: nn.Module, X_clean: torch.Tensor, y_labels: torch.Tensor, epochs=100, verbose=True) -> nn.Module:
    '''
    A simple reusable trainer for IBP models on small datasets
    '''
    X_clean = X_clean.squeeze()
    y_labels = y_labels.squeeze()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_criterion = nn.CrossEntropyLoss()
    model.train()

    step = 0
    pbar = tqdm(range(epochs), desc="Training", disable=not verbose)
    for i in pbar:
        optimizer.zero_grad()
        logits = model.forward(X_clean)
        loss = loss_criterion(logits, y_labels)
        loss.backward()
        optimizer.step()
        step += 1

        if i % 20 == 0:
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    if verbose:
        print(f"Training complete. Final Loss: {loss.item():.4f}")

    return model