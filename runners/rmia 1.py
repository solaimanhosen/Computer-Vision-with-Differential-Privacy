import torch
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import time
import torch
from torch.utils.data import random_split, TensorDataset, ConcatDataset, DataLoader, Subset
import torchvision.transforms as T
import torch.nn.functional as F
import numpy as np

'''
Splits a dataset into 4 equal parts

input: a pytorch dataset
output: a dictionary with the keys: 
        "shadow_in": shadow_in,
        "shadow_out": shadow_out,
        "target_in": target_in,
        "test": test,
'''
def split_dataset(dataset, seed=82):
    
    augment_transform = T.Compose([
    T.RandomResizedCrop(32, scale=(0.8, 1.0)),
    T.RandomHorizontalFlip(),
    T.ColorJitter(0.2, 0.2, 0.2, 0.1),
    T.RandomGrayscale(p=0.1),
    #T.ToTensor(),
    ])
    
    train = dataset
    #test = dataset[1]
    total_len = len(train)
    part_len = total_len // 4

    torch.manual_seed(seed)
    indices = torch.randperm(total_len)
    lengths = [part_len] * 4
    #lengths.append(len(test))
    remainder = total_len - sum(lengths)
    if remainder:
        lengths[0] += remainder  # assign leftover to shadow_in
    
    shadow_in, target_in, target_out, shadow_out = random_split(train, lengths)
        
    return {
        "shadow_in": shadow_in,
        "shadow_out": shadow_out,
        "target_in": target_in,
        "test": target_out,
    }
    
def run_model(model, dataset, device="cuda", batch_size=64):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    all_logits = []
    all_labels = []
    correct = 0
    total = 0

    model.eval()
    model.to(device)

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x).detach().cpu()
            preds = torch.argmax(logits, dim=1)
            true = torch.argmax(y, dim=1) if y.ndim == 2 else y
            correct += (preds == true).sum().item()
            total += y.size(0)
            all_logits.append(logits)
            all_labels.append(y.cpu())
    acc = correct / total if total > 0 else 0
    print(f"Logit classification accuracy: {acc * 100:.2f}%")
    probs = F.softmax(logits, dim=1)
    max_conf = probs.max(dim=1).values
    model.cpu()
    return torch.cat(all_logits), torch.cat(all_labels), np.mean(max_conf.cpu().tolist())
    

'''
outputs a labeled membership database

input: model: model to get membership info from
       in_set: dataset used to train the model
       out_set: dataset NOT used to train the model
       
output: a dataset to test for membership
'''    
def label_dataset(model, in_set, out_set, device = "cuda"):
    model.eval()
    
       # Extract logits and labels in batches
    in_conf = 0 
    if in_set is not None:
        data_in, labels_in, in_conf = run_model(model, in_set, device)
        domain_in = torch.ones(data_in.size(0), dtype=torch.long)
        tmp_in = TensorDataset(data_in, labels_in, domain_in)
    
    data_out, labels_out, out_conf = run_model(model, out_set, device)
    
    gap = in_conf - out_conf
    print(f"Avg member confidence:     {in_conf:.4f}")
    print(f"Avg non-member confidence: {out_conf:.4f}")
    print(f"Confidence gap:            {gap:.4f}")

    # Domain labels: 1 for in-distribution, 0 for out-of-distribution
    domain_out = torch.zeros(data_out.size(0), dtype=torch.long)

    # Create TensorDatasets
    tmp_out = TensorDataset(data_out, labels_out, domain_out)
    
    if in_set is not None:
        return ConcatDataset([tmp_in, tmp_out])  # must return (data, label, domain)
    return tmp_out
    
   
    
def run_rmia(
    target_probs,          # shape: (B, C)
    reference_probs,       # shape: (B, C)
    population_probs,      # shape: (P, C)
    member_labels,         # shape: (B,)
    threshold: float = 1.0,
    sweep_offline_a: bool = True
):

    offline_a_values = np.linspace(0.0, 1.0, 10) if sweep_offline_a else [0.0]
    best_auc = -1
    best_scores = None
    best_offline_a = None
    best_metrics = {}

    start = time.time()

    for offline_a in offline_a_values:
        # Compute marginals
        px_marg = ((1 + offline_a) / 2) * reference_probs + ((1 - offline_a) / 2)
        ratio_x = target_probs / px_marg  # shape (B,)

        pop_avg = np.mean(population_probs)
        pz_marg = ((1 + offline_a) / 2) * pop_avg + ((1 - offline_a) / 2)
        ratio_z = population_probs / pz_marg  # shape (P,)

        # Broadcast division: (B, P)
        ratios = ratio_x[:, np.newaxis] / ratio_z[np.newaxis, :]
        scores = np.mean(ratios > threshold, axis=1)  # shape (B,)

        pred_labels = scores > threshold

        accuracy = accuracy_score(member_labels, pred_labels)
        precision = precision_score(member_labels, pred_labels)
        recall = recall_score(member_labels, pred_labels)
        auc = roc_auc_score(member_labels, scores)

        print(f"[RMIA] offline_a={offline_a:.2f} -> AUC: {auc:.4f}, Acc: {accuracy:.4f}, Prec: {precision:.4f}, Rec: {recall:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_scores = scores
            best_offline_a = offline_a
            best_metrics = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'auc': auc
            }

    total_time = time.time() - start

    print(f"\n Best offline_a = {best_offline_a:.2f} with AUC = {best_auc:.4f}")



    return best_scores, member_labels, total_time

    
import torch
import numpy as np

def dataset_to_numpy(dataset):
    """
    Extracts all data and targets from a PyTorch Dataset into NumPy arrays.

    Args:
        dataset (torch.utils.data.Dataset): PyTorch dataset.

    Returns:
        tuple: (data_numpy, targets_numpy)
            data_numpy: numpy array of data samples
            targets_numpy: numpy array of targets/labels
    """
    data_list = []
    targets_list = []

    for i in range(len(dataset)):
        data, cls, target = dataset[i]

        # Convert data and target to numpy arrays
        if isinstance(data, torch.Tensor):
            data = torch.softmax(data, dim=-1)
            data = data[cls]
            data = data.numpy()
        if isinstance(target, torch.Tensor):
            target = target.numpy()

        data_list.append(data)
        targets_list.append(target)

    # Stack into single numpy arrays
    data_numpy = np.stack(data_list)
    targets_numpy = np.stack(targets_list)

    return data_numpy, targets_numpy
    
    
"""
    RMIA attack with offline_a sweep.

    Args:
        target_probs
        reference_probs
        population_probs

    Returns:
        best_scores (list):
        best_true_labels (list): ground truth member labels
        best_offline_a (float): value of offline_a that gave best AUC
        best_auc (float): AUC score for best offline_a
        total_time (float): seconds taken
"""
    
def rmia_attk(DSt, DSr, DSp):
    target_logits, membership_values = dataset_to_numpy(DSt)
    reference_logits, _ = dataset_to_numpy(DSr)
    population_logits, _ = dataset_to_numpy(DSp)
    
    return run_rmia(target_logits, reference_logits, population_logits, membership_values)
    
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    roc_auc_score,
    roc_curve,
)

"""
    Evaluates binary classification performance, saves metrics and ROC curve.

    Parameters:
        y_true (array-like): Ground truth binary labels (0 or 1).
        y_scores (array-like): Predicted scores or probabilities.
        attack (str): Name of the attack or condition (for 'Attack' column).
        output_dir (str): Folder to save metrics and plot.
        threshold (float): Score threshold for binary classification.

    Returns:
        dict: Dictionary of calculated metrics.
    """

def evaluate(y_true, y_scores, time, attack, output_dir='model_metrics_output', threshold=0.5):
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_pred = (y_scores >= threshold).astype(int)

    # Metrics
    accuracy = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_scores)

    # ROC Curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    def get_tpr_at_fpr(target_fpr):
        indices = np.where(fpr <= target_fpr)[0]
        return np.max(tpr[indices]) if len(indices) > 0 else 0.0

    tpr_at_fpr_0 = get_tpr_at_fpr(0.0)
    tpr_at_fpr_0001 = get_tpr_at_fpr(0.001)
    tpr_at_fpr_001 = get_tpr_at_fpr(0.01)
    tpr_at_fpr_01 = get_tpr_at_fpr(0.1)

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save or append metrics to CSV
    metrics = {
        'Attack': attack,
        'Accuracy': accuracy,
        'Recall': recall,
        'Precision': precision,
        'AUC': auc,
        'TPR@FPR=0.00': tpr_at_fpr_0,
        'TPR@FPR=0.001': tpr_at_fpr_0001,
        'TPR@FPR=0.01': tpr_at_fpr_001,
        'TPR@FPR=0.10': tpr_at_fpr_01,
        'time': time,
    }

    metrics_path = os.path.join(output_dir, 'metrics.csv')

    df_new = pd.DataFrame([metrics])

    if os.path.exists(metrics_path):
        df_existing = pd.read_csv(metrics_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
    else:
        df_combined = df_new

    df_combined.to_csv(metrics_path, index=False)

    # Save ROC curve plot
    roc_path = os.path.join(output_dir, f'roc_curve_{attack}.png')

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.2f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random baseline')
    plt.scatter([0.0, 0.001, 0.01, 0.1], [tpr_at_fpr_0, tpr_at_fpr_0001, tpr_at_fpr_001, tpr_at_fpr_01],
                color='red', label='TPR at FPR = 0, 0.001, 0.01, 0.1')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {attack}')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(roc_path)
    plt.close()

    # Return metrics as dictionary
    return {
        **metrics,
        'metrics_csv_path': metrics_path,
        'roc_curve_path': roc_path
    }

SHADOW_MODELS = 1#256
device = "cuda" if torch.cuda.is_available() else "cpu"
datasets = split_dataset(replace_with_mnist_dataloader)
seed = 123
shadowDataset = []
for n in range(SHADOW_MODELS):
  seed = seed+1
  torch.manual_seed(seed)
  '''
  Train a model with the datasets['shadow_in'], test with datasets['shadow_out']
  '''
  DSs = label_dataset(model, datasets["shadow_in"], datasets["shadow_out"], device)
  shadowDataset.append(DSs)
DSs = ConcatDataset(shadowDataset)

#use the final model to make the population dataset
DSp = label_dataset(model, None, datasets["shadow_out"], device)

'''
Train the model you will attack with the datasets['target_in'], test with datasets['test']
'''
DSt = label_dataset(model, datasets["target_in"], datasets["test"], device)

score, target, time = rmia_attk(DSt, DSs, DSp)
evaluate(target, score, time, "RMIA", folder)
