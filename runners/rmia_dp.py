# save as rmia_demo_dp.py and run with: python rmia_demo_dp.py
import os
import time
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import random_split, DataLoader, TensorDataset, ConcatDataset, Subset
import torchvision.transforms as T
import torchvision.datasets as datasets
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import pandas as pd

# OPACUS
try:
    from opacus import PrivacyEngine
except Exception as e:
    raise ImportError("opacus is required for DP training. Install with: pip install opacus") from e

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# Small CNN (kept for CIFAR baseline; we primarily use timm ResNet)
# -------------------------
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10, in_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))      # -> (B, 32, 32, 32)
        x = self.pool(F.relu(self.conv2(x)))  # -> (B, 64, 16, 16)
        x = self.pool(x)               # -> (B, 64, 8, 8)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# -------------------------
# Dataset split helper
# -------------------------
def split_dataset(torchvision_dataset, seed=82):
    total_len = len(torchvision_dataset)
    part_len = total_len // 4
    lengths = [part_len] * 4
    remainder = total_len - sum(lengths)
    lengths[0] += remainder  # leftover -> shadow_in

    torch.manual_seed(seed)
    subsets = random_split(torchvision_dataset, lengths)
    return {
        "shadow_in": subsets[0],
        "target_in": subsets[1],
        "target_out": subsets[2],
        "shadow_out": subsets[3],
    }

# -------------------------
# model evaluation -> logits + labels
# -------------------------
def run_model(model, dataset, device="cuda", batch_size=128):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    model.to(device)
    all_logits = []
    all_labels = []
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)  # (batch, C)
            logits_cpu = logits.detach().cpu()
            preds = torch.argmax(logits_cpu, dim=1)
            if y.ndim == 2 and y.size(1) > 1:
                true = torch.argmax(y, dim=1)
            else:
                true = y
            correct += (preds == true).sum().item()
            total += true.size(0)
            all_logits.append(logits_cpu)
            all_labels.append(true.cpu())

    if total == 0:
        return torch.empty(0), torch.empty(0), 0.0

    all_logits = torch.cat(all_logits, dim=0)       # (N, C)
    all_labels = torch.cat(all_labels, dim=0)       # (N,)
    probs = F.softmax(all_logits, dim=1)
    max_conf = probs.max(dim=1).values.mean().item()

    acc = correct / total
    print(f"[run_model] accuracy = {acc*100:.2f}%, mean max-conf = {max_conf:.4f}")

    model.cpu()
    return all_logits, all_labels, max_conf

# -------------------------
# build labeled membership dataset
# -------------------------
def label_dataset(model, in_set, out_set, device="cuda"):
    model.eval()
    datasets_list = []
    if in_set is not None:
        logits_in, labels_in, in_conf = run_model(model, in_set, device)
        domain_in = torch.ones(labels_in.size(0), dtype=torch.long)
        tmp_in = TensorDataset(logits_in, labels_in, domain_in)
        datasets_list.append(tmp_in)
    logits_out, labels_out, out_conf = run_model(model, out_set, device)
    domain_out = torch.zeros(labels_out.size(0), dtype=torch.long)
    tmp_out = TensorDataset(logits_out, labels_out, domain_out)
    datasets_list.append(tmp_out)

    gap = (in_conf if in_set is not None else 0.0) - out_conf
    print(f"Avg member conf: {(in_conf if in_set is not None else 0.0):.4f}, Avg non-member conf: {out_conf:.4f}, gap: {gap:.4f}")

    if len(datasets_list) == 1:
        return datasets_list[0]
    return ConcatDataset(datasets_list)

# -------------------------
# dataset_to_numpy
# -------------------------
def dataset_to_numpy(dataset):
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    all_probs = []
    all_domain = []
    for item in loader:
        if len(item) == 3:
            logits_b, _, domain_b = item
        else:
            logits_b = item[0]
            domain_b = item[-1]
        if isinstance(logits_b, torch.Tensor):
            probs_b = F.softmax(logits_b, dim=1).numpy()
        else:
            probs_b = logits_b
        all_probs.append(probs_b)
        all_domain.append(domain_b.numpy())

    probs_np = np.vstack(all_probs) if len(all_probs) > 0 else np.empty((0,0))
    domain_np = np.concatenate(all_domain) if len(all_domain) > 0 else np.empty((0,), dtype=int)
    return probs_np, domain_np

# -------------------------
# RMIA attack
# -------------------------
def run_rmia(target_probs, reference_probs, population_probs, member_labels,
             threshold: float = 1.0, sweep_offline_a: bool = True):
    offline_a_values = np.linspace(0.0, 1.0, 10) if sweep_offline_a else [0.0]
    best_auc = -1.0
    best_scores = None
    best_a = None
    best_metrics = {}
    start = time.time()

    pop_avg_per_class = np.mean(population_probs, axis=0)  # (C,)

    for offline_a in offline_a_values:
        px_marg = ((1 + offline_a) / 2.0) * reference_probs + ((1 - offline_a) / 2.0)
        ratio_x = target_probs / (px_marg + 1e-12)
        pz_marg = ((1 + offline_a) / 2.0) * pop_avg_per_class + ((1 - offline_a) / 2.0)
        ratio_z = pop_avg_per_class / (pz_marg + 1e-12)  # (C,)
        ratios = ratio_x / (ratio_z[np.newaxis, :])     # (B,C)
        scores = np.mean(ratios > threshold, axis=1)    # (B,)

        pred_labels = (scores >= 0.5).astype(int)
        try:
            accuracy = accuracy_score(member_labels, pred_labels)
        except ValueError:
            accuracy = 0.0
        precision = precision_score(member_labels, pred_labels, zero_division=0)
        recall = recall_score(member_labels, pred_labels, zero_division=0)
        try:
            auc = roc_auc_score(member_labels, scores)
        except ValueError:
            auc = 0.5

        print(f"[RMIA] a={offline_a:.2f} -> AUC={auc:.4f}, Acc={accuracy:.4f}, Prec={precision:.4f}, Rec={recall:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_scores = scores
            best_a = offline_a
            best_metrics = {'accuracy': accuracy, 'precision': precision, 'recall': recall, 'auc': auc}

    total_time = time.time() - start
    print(f"Best offline_a={best_a:.3f} with AUC={best_auc:.4f} (time {total_time:.2f}s)")
    return best_scores, member_labels, total_time, best_metrics

# -------------------------
# Evaluation util
# -------------------------
def evaluate(y_true, y_scores, elapsed_time, attack_name, output_dir='model_metrics_output', threshold=0.5):
    os.makedirs(output_dir, exist_ok=True)
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred = (y_scores >= threshold).astype(int)
    accuracy = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred, zero_division=0)
    precision = precision_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_scores)

    fpr, tpr, thr = roc_curve(y_true, y_scores)
    def tpr_at_fpr(val):
        idx = np.where(fpr <= val)[0]
        return np.max(tpr[idx]) if len(idx) > 0 else 0.0
    metrics = {
        'Attack': attack_name,
        'Accuracy': accuracy,
        'Recall': recall,
        'Precision': precision,
        'AUC': auc,
        'TPR@FPR=0.00': tpr_at_fpr(0.0),
        'TPR@FPR=0.001': tpr_at_fpr(0.001),
        'TPR@FPR=0.01': tpr_at_fpr(0.01),
        'TPR@FPR=0.10': tpr_at_fpr(0.1),
        'time': elapsed_time
    }
    df_path = os.path.join(output_dir, 'metrics.csv')
    df_new = pd.DataFrame([metrics])
    if os.path.exists(df_path):
        df_existing = pd.read_csv(df_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new
    df_combined.to_csv(df_path, index=False)

    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'AUC={auc:.3f}')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title(f'ROC - {attack_name}')
    plt.legend()
    plt.grid(True)
    roc_path = os.path.join(output_dir, f'roc_{attack_name}.png')
    plt.savefig(roc_path); plt.close()
    return metrics, roc_path

from opacus.validators import ModuleValidator
# -------------------------
# Helper: create model (handles MNIST 1-channel tweak)
# -------------------------
def create_model(name='resnet18', num_classes=10, dataset_name='CIFAR10'):
    # Create timm model
    model = timm.create_model(name, pretrained=False, num_classes=num_classes)
    # If MNIST (1-channel) adapt first conv and maxpool for small images:
    if dataset_name == 'MNIST':
        # make first conv accept 1 channel and be friendly to small images
        # use kernel_size=3, stride=1, padding=1 and remove maxpool
        try:
            in_ch = 1
            model.conv1 = nn.Conv2d(in_ch, model.conv1.out_channels,
                                     kernel_size=3, stride=1, padding=1, bias=False)
            # remove maxpool (ResNet's original maxpool is too aggressive for 28x28)
            if hasattr(model, 'maxpool'):
                model.maxpool = nn.Identity()
        except Exception:
            # fallback: if the model doesn't have conv1 attribute, ignore
            pass

    # ✅ Replace BatchNorm with GroupNorm for DP compatibility
    model = ModuleValidator.fix(model)
    errors = ModuleValidator.validate(model, strict=False)
    if len(errors) == 0:
        print("Model is DP-compatible ✅")
    else:
        print("Remaining validation issues:", errors)

    return model

# -------------------------
# Main demo pipeline (with DP option)
# -------------------------
def main_demo(dataset_name='MNIST',
              quick_train=False,
              dp_training=True,
              target_epsilon=5.0,
              target_delta=None,
              max_grad_norm=1.0,
              epochs=50,
              batch_size=128):
    """
    - dp_training: if True, train with DP-SGD using Opacus.
    - target_epsilon: desired epsilon for DP (only used if dp_training=True)
    - target_delta: delta; if None, set to 1 / n_train
    - max_grad_norm: clipping norm
    - epochs: number of training epochs for target model (if quick_train True, this will be 1)
    - batch_size: training batch size
    """

    # Choose dataset and transforms
    if dataset_name == 'CIFAR10':
        transform = T.Compose([
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
        ])
        full = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        num_classes = 10
    elif dataset_name == 'MNIST':
        # For MNIST keep 1-channel and keep size 28x28 (we adapted resnet conv1 above)
        transform = T.Compose([
            T.ToTensor(),
            T.Normalize((0.1307,), (0.3081,))
        ])
        full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        num_classes = 10
    else:
        raise ValueError("dataset_name must be CIFAR10 or MNIST")

    # split into 4 parts
    parts = split_dataset(full, seed=123)

    # Build model (timm)
    model = create_model('resnet18', num_classes=num_classes, dataset_name=dataset_name)
    model = model.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(parts['target_in'], batch_size=batch_size, shuffle=True, drop_last=True)

    # DP config
    if dp_training:
        # Choose delta if not provided
        n_train = len(parts['target_in'])
        if target_delta is None:
            target_delta = 1.0 / float(max(1, n_train))
        print(f"[DP] Requesting ε={target_epsilon}, δ={target_delta}, epochs={epochs}, max_grad_norm={max_grad_norm}")

        privacy_engine = PrivacyEngine(accountant='rdp')
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            epochs=epochs,
            max_grad_norm=max_grad_norm,
        )
    else:
        # Not DP: if quick_train, lower epochs
        if quick_train:
            epochs = 1

    # Train model (target)
    model.train()
    for ep in range(epochs):
        running = 0.0
        for i, (x, y) in enumerate(train_loader):
            x = x.to(device); y = y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            running += loss.item()
            if quick_train and i > 10:
                break
        print(f"Epoch {ep+1}, loss={running/(i+1):.4f}")

    # If DP, get final epsilon
    if dp_training:
        try:
            # privacy_engine variable exists only if dp_training True
            eps = privacy_engine.get_epsilon(target_delta)
            print(f"[DP] Training finished. Achieved ε = {eps:.3f} with δ = {target_delta}")
        except Exception as e:
            print("[DP] Could not fetch epsilon from PrivacyEngine:", e)

    # Build shadow dataset(s) -- for speed we reuse same model here (but ideally train separate shadow models)
    SHADOW_MODELS = 1
    shadow_datasets = []
    for s in range(SHADOW_MODELS):
        ds = label_dataset(model, parts['shadow_in'], parts['shadow_out'], device=device)
        shadow_datasets.append(ds)
    DSs = ConcatDataset(shadow_datasets) if len(shadow_datasets) > 1 else shadow_datasets[0]

    # Build population dataset (non-members only) using shadow_out
    DSp = label_dataset(model, None, parts['shadow_out'], device=device)

    # Build target labeled dataset (member + non-member)
    DSt = label_dataset(model, parts['target_in'], parts['target_out'], device=device)

    # convert to numpy arrays for RMIA (probabilities + domain labels)
    target_probs, target_domain = dataset_to_numpy(DSt)
    ref_probs, _ = dataset_to_numpy(DSs)            # reference_probs
    pop_probs, _ = dataset_to_numpy(DSp)            # population_probs

    # Run RMIA attack
    scores, labels, elapsed, metrics = run_rmia(target_probs, ref_probs, pop_probs, target_domain, sweep_offline_a=True)
    print("RMIA metrics (best):", metrics)

    # Evaluate and save
    ev, roc_path = evaluate(labels, scores, elapsed, "RMIA_demo_DP" if dp_training else "RMIA_demo", output_dir='model_metrics_output')
    print("Saved ROC to:", roc_path)
    print("Saved metrics to model_metrics_output/metrics.csv")
    return metrics

if __name__ == "__main__":
    # Example runs:
    # Non-private quick demo:
    # main_demo('MNIST', quick_train=True, dp_training=False, epochs=1)
    #
    # Private full training example (MNIST) with ε=5:
    main_demo('MNIST', quick_train=False, dp_training=True, target_epsilon=1000.0, epochs=50, batch_size=128)
