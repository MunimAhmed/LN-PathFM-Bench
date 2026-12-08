# src/main_utils/evaluation_utils/monte_carlo_prediction.py

import logging
from typing import Dict, Optional, Union
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

def monte_carlo_prediction(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    n_iter: int = 10,
    writer: Optional[SummaryWriter] = None,
    fold: int = 1,
    heads: Optional[Dict[str, int]] = None
) -> Dict[str, Union[Dict[str, np.ndarray], np.ndarray]]:
    """
    Monte Carlo prediction that works for both single‑head and multi‑head models.

    Returns:
        {
          'all_logits': np.ndarray of shape (n_iter, N, C) for single‑head,
                        or dict head_name -> (n_iter, N, C) for multi‑head.
          'all_labels': np.ndarray of shape (N,) for single‑head,
                        or dict head_name -> (N,) for multi‑head.
        }
    """
    model.eval()
    model.to(device)

    # Enable MC Dropout (if model has a .dropout attribute)
    if hasattr(model, 'dropout') and isinstance(model.dropout, torch.nn.Dropout):
        model.dropout.train()

    # Determine label format and model output format from first batch
    first_batch = next(iter(dataloader))
    _, sample_labels = first_batch
    is_label_dict = isinstance(sample_labels, dict)

    sample_inputs, _ = first_batch
    sample_inputs = sample_inputs.to(device)
    with torch.no_grad():
        sample_output = model(sample_inputs, mc_dropout=False)
    is_model_dict = isinstance(sample_output, dict)

    # ---- Collect ground‑truth labels ----
    if is_label_dict:
        all_labels: Dict[str, list] = {}
        head_names = list(sample_labels.keys())
        for hn in head_names:
            all_labels[hn] = []
    else:
        all_labels: list = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc='Collecting labels', leave=False):
            if is_label_dict:
                for hn in head_names:
                    all_labels[hn].extend(labels[hn].cpu().numpy())
            else:
                all_labels.extend(labels.cpu().numpy())

    if is_label_dict:
        total_samples = len(all_labels[head_names[0]])
        for hn in head_names:
            all_labels[hn] = np.array(all_labels[hn], dtype=np.int64)
    else:
        all_labels = np.array(all_labels, dtype=np.int64)
        total_samples = all_labels.shape[0]

    if total_samples == 0:
        raise ValueError("Empty DataLoader")

    # ---- Determine number of classes ----
    if is_model_dict:
        # Multi‑head: use the provided heads or infer from sample_output
        if heads is None:
            heads = {name: logits.size(-1) for name, logits in sample_output.items()}
    else:
        # Single‑head: ignore heads, use sample_output shape
        num_classes = sample_output.dim() == 1 and 1 or sample_output.size(1)

    # ---- Allocate storage for logits ----
    if is_model_dict:
        all_logits: Dict[str, np.ndarray] = {}
        for hn, ncls in heads.items():
            all_logits[hn] = np.zeros((n_iter, total_samples, ncls), dtype=np.float32)
    else:
        all_logits = np.zeros((n_iter, total_samples, num_classes), dtype=np.float32)

    # ---- Monte Carlo loop ----
    for iter_idx in range(n_iter):
        sample_offset = 0
        pbar = tqdm(dataloader, desc=f'Fold {fold} MC iter {iter_idx+1}/{n_iter}', leave=False)
        for inputs, _ in pbar:
            inputs = inputs.to(device)
            with torch.no_grad():
                logits = model(inputs, mc_dropout=True)

            batch_size = inputs.size(0)
            if is_model_dict:
                for hn, logit_tensor in logits.items():
                    arr = logit_tensor.cpu().numpy()
                    all_logits[hn][iter_idx, sample_offset:sample_offset+batch_size, :] = arr
            else:
                arr = logits.dim() == 1 and logits.cpu().numpy().reshape(-1, 1) or logits.cpu().numpy()
                all_logits[iter_idx, sample_offset:sample_offset+batch_size] = arr

            sample_offset += batch_size

        if sample_offset != total_samples:
            raise RuntimeError(f"Iteration {iter_idx+1}: expected {total_samples} samples but got {sample_offset}")

    if writer is not None:
        writer.add_scalar(f'Fold{fold}/MC_Iterations', n_iter, fold)
        writer.add_scalar(f'Fold{fold}/Num_Samples', total_samples, fold)

    return {
        'all_logits': all_logits,
        'all_labels': all_labels
    }