# save as rmia_demo.py and run with: python rmia_demo.py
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

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# Small CNN (for demo only)
# -------------------------
class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))      # -> (B, 32, 32, 32)
        x = self.pool(F.relu(self.conv2(x)))  # -> (B, 64, 16, 16)
        x = self.pool(x)               # <— ADD THIS LINE to make (B, 64, 8, 8)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

# -------------------------
# Dataset split helper
# -------------------------
def split_dataset(torchvision_dataset, seed=82):
    """
    Split a torchvision dataset (train portion) into 4 roughly equal parts:
    shadow_in, shadow_out, target_in, test (target_out).
    Returns dictionary of Subsets.
    """
    total_len = len(torchvision_dataset)
    part_len = total_len // 4
    lengths = [part_len] * 4
    remainder = total_len - sum(lengths)
    lengths[0] += remainder  # put leftover into shadow_in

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
    """
    Run model on dataset and return:
      - logits_tensor (N, C) on cpu
      - labels_tensor (N,) on cpu (domain labels or class labels depending on input dataset)
      - mean_max_confidence (float)
    """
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
            # y is expected to be scalar class indices (not one-hot)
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
    """
    Produce TensorDataset of (logits, class_label, domain)
      - domain = 1 for in_set (members)
      - domain = 0 for out_set (non-members)
    If in_set is None, only build out_set (domain=0).
    """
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
# robust dataset_to_numpy
# -------------------------
def dataset_to_numpy(dataset):
    """
    Expect dataset of (logits, class_label, domain) (TensorDataset style).
    Returns:
      - probs_np: shape (N, C) (softmaxed)
      - domain_np: shape (N,) domain labels (0/1)
    Works for TensorDataset, ConcatDataset of TensorDatasets, and Subset of TensorDataset.
    """
    # We'll use a DataLoader to batch through dataset (works for Subset/Concat)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    all_probs = []
    all_domain = []
    for item in loader:
        # loader returns a tuple of batch elements; for our layout we expect exactly 3 elements:
        # (logits_batch, class_labels_batch, domain_batch)
        if len(item) == 3:
            logits_b, _, domain_b = item
        else:
            # in case someone created TensorDataset differently, try to be forgiving:
            logits_b = item[0]
            domain_b = item[-1]
        # logits can be torch.Tensor on cpu
        if isinstance(logits_b, torch.Tensor):
            probs_b = F.softmax(logits_b, dim=1).numpy()
        else:
            # assume numpy already
            probs_b = logits_b
        all_probs.append(probs_b)
        all_domain.append(domain_b.numpy())

    probs_np = np.vstack(all_probs) if len(all_probs) > 0 else np.empty((0,0))
    domain_np = np.concatenate(all_domain) if len(all_domain) > 0 else np.empty((0,), dtype=int)
    return probs_np, domain_np

# -------------------------
# Corrected RMIA attack
# -------------------------
def run_rmia(target_probs, reference_probs, population_probs, member_labels,
             threshold: float = 1.0, sweep_offline_a: bool = True):
    """
    target_probs: (B, C)
    reference_probs: (B, C)  (model outputs on reference dataset)
    population_probs: (P, C) (model outputs for population)
    member_labels: (B,)      binary domain labels (1=member,0=non-member)

    Returns: best_scores (B,), best_labels (B,), total_time
    """
    offline_a_values = np.linspace(0.0, 1.0, 10) if sweep_offline_a else [0.0]
    best_auc = -1.0
    best_scores = None
    best_a = None
    best_metrics = {}
    start = time.time()

    # population average per class
    pop_avg_per_class = np.mean(population_probs, axis=0)  # shape (C,)

    for offline_a in offline_a_values:
        # px_marg: per-target-sample per-class marginal
        px_marg = ((1 + offline_a) / 2.0) * reference_probs + ((1 - offline_a) / 2.0)
        # elementwise ratio (B, C)
        ratio_x = target_probs / (px_marg + 1e-12)

        pz_marg = ((1 + offline_a) / 2.0) * pop_avg_per_class + ((1 - offline_a) / 2.0)
        ratio_z = pop_avg_per_class / (pz_marg + 1e-12)  # shape (C,)

        # divide ratio_x (B,C) by ratio_z (C,) -> (B,C)
        ratios = ratio_x / (ratio_z[np.newaxis, :])

        # produce a scalar score per target sample (mean of per-class indicators)
        scores = np.mean(ratios > threshold, axis=1)  # (B,)

        # use scores to compute metrics
        # predicted members if score > 0.5 (you can change)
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
# Evaluation util (same as yours, saved to disk)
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

# -------------------------
# Main demo pipeline
# -------------------------
def main_demo(dataset_name='CIFAR10', quick_train=True):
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
        transform = T.Compose([T.ToTensor(), T.Normalize((0.1307,), (0.3081,))])
        full = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
        num_classes = 10
    else:
        raise ValueError("dataset_name must be CIFAR10 or MNIST")

    # split into 4 parts
    parts = split_dataset(full, seed=123)
    # quick small training - a few batches so pipeline runs; increase epochs for real attack

    # model = SmallCNN(num_classes=num_classes).to(device)
    model = timm.create_model('resnet18', pretrained=False, num_classes=num_classes)

    # Modify first conv layer for MNIST (1 input channel)
    if model.conv1.in_channels == 3:
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

    model = model.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    # train briefly on parts['target_in'] as an example target model
    train_loader = DataLoader(parts['target_in'], batch_size=128, shuffle=True)
    epochs = 1 if quick_train else 50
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
            # quick break to speed up demo
            if quick_train and i > 10:
                break
        print(f"Epoch {ep+1}, loss={running/(i+1):.4f}")

    # Build shadow dataset(s)
    SHADOW_MODELS = 1
    shadow_datasets = []
    for s in range(SHADOW_MODELS):
        # Here we use the same trained model for demo; in real experiments you train separate shadow models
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
    ev, roc_path = evaluate(labels, scores, elapsed, "RMIA_demo", output_dir='model_metrics_output')
    print("Saved ROC to:", roc_path)
    print("Saved metrics to model_metrics_output/metrics.csv")
    return metrics

if __name__ == "__main__":
    main_demo('MNIST', quick_train=False)
