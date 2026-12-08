# src/main_utils/evaluation_utils/deterministic_prediction.py

import logging
from typing import Any, Dict, Optional, List, Union

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from main_utils.evaluation_utils import _extract_inputs_and_labels


def deterministic_prediction(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    heads: Optional[Dict[str, int]] = None,
    writer: Optional[SummaryWriter] = None,
    fold: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Run deterministic evaluation over a dataloader (model in eval mode, no MC sampling)
    and collect logits and labels in a format similar to `monte_carlo_prediction`.

    Parameters
    ----------
    model:
        Trained model to evaluate.
    dataloader:
        DataLoader providing evaluation batches.
    device:
        Device on which the model runs.
    heads:
        Optional mapping from head_name to number of classes for that head.
        Used only to detect multi-head vs single-head configuration and
        for consistency with `monte_carlo_prediction`.
    writer:
        Optional TensorBoard SummaryWriter for logging simple evaluation metadata.
    fold:
        Optional fold index for logging.

    Returns
    -------
    Single-head:
        {
          'all_logits': np.ndarray of shape (N, C),
          'all_labels': np.ndarray of shape (N,)
        }

    Multi-head:
        {
          'all_logits': {
              head_name: np.ndarray of shape (N, C)
          },
          'all_labels': {
              head_name: np.ndarray of shape (N,)
          }
        }
    """
    model.eval()
    model.to(device)

    # Detect multi-head setup in the same spirit as monte_carlo_prediction
    multi_head = (heads is not None) and (len(heads) > 1)

    logging.info(
        "Starting deterministic evaluation over %d batches (%s).",
        len(dataloader),
        "multi-head" if multi_head else "single-head",
    )

    if multi_head:
        # Collect logits and labels per head
        logits_store: Dict[str, List[np.ndarray]] = {h: [] for h in heads}
        labels_store: Dict[str, List[np.ndarray]] = {h: [] for h in heads}
    else:
        # Single-head storage
        logits_store_single: List[np.ndarray] = []
        labels_store_single: List[np.ndarray] = []

    total_samples = 0

    for batch_idx, batch in enumerate(dataloader):
        inputs, labels = _extract_inputs_and_labels(batch, heads or {})

        if inputs is None:
            logging.warning(
                "deterministic_prediction: no inputs found in batch %d; skipping batch.",
                batch_idx,
            )
            continue

        # Move inputs to the target device, supporting tensor or dict-of-tensors inputs
        if isinstance(inputs, dict):
            model_inputs = {
                k: v.to(device) if torch.is_tensor(v) else v
                for k, v in inputs.items()
            }
        elif torch.is_tensor(inputs):
            model_inputs = inputs.to(device)
        else:
            # Non-tensor inputs (e.g., tokenized structures) are passed as-is and
            # assumed to be device-aware inside the model.
            model_inputs = inputs

        with torch.no_grad():
            outputs = model(model_inputs)

        # Normalize outputs to a dict keyed by head name when in multi-head mode
        if multi_head:
            if not isinstance(outputs, dict):
                logging.error(
                    "deterministic_prediction: expected dict outputs for multi-head "
                    "model but got %s.",
                    type(outputs).__name__,
                )
                raise TypeError("Multi-head deterministic prediction requires dict outputs.")

            # Logits per head
            batch_size: Optional[int] = None
            for head_name, num_classes in heads.items():
                if head_name not in outputs:
                    logging.error(
                        "deterministic_prediction: head '%s' not found in model outputs.",
                        head_name,
                    )
                    raise KeyError(f"Head '{head_name}' missing in model outputs.")

                logit_tensor = outputs[head_name]
                if not torch.is_tensor(logit_tensor):
                    logit_tensor = torch.tensor(np.array(logit_tensor))

                if logit_tensor.dim() == 1:
                    logit_tensor = logit_tensor.unsqueeze(1)

                b = logit_tensor.shape[0]
                batch_size = b if batch_size is None else batch_size

                logits_np = logit_tensor.cpu().numpy()
                logits_store[head_name].append(logits_np)

            # Labels per head (if available)
            if labels is not None:
                if isinstance(labels, dict):
                    for head_name in heads.keys():
                        if head_name in labels and labels[head_name] is not None:
                            lab = labels[head_name]
                            if torch.is_tensor(lab):
                                lab_np = lab.cpu().numpy()
                            else:
                                lab_np = np.array(lab)
                            labels_store[head_name].append(lab_np)
                else:
                    # Shared labels for all heads
                    if torch.is_tensor(labels):
                        lab_np = labels.cpu().numpy()
                    else:
                        lab_np = np.array(labels)
                    for head_name in heads.keys():
                        labels_store[head_name].append(lab_np)

        else:
            # Single-head case: allow tensor or dict outputs and reduce to a single head
            if isinstance(outputs, dict):
                # take the first key as the active head (consistent with training configuration)
                first_head = next(iter(outputs.keys()))
                logit_tensor = outputs[first_head]
            else:
                logit_tensor = outputs

            if not torch.is_tensor(logit_tensor):
                logit_tensor = torch.tensor(np.array(logit_tensor))

            if logit_tensor.dim() == 1:
                logit_tensor = logit_tensor.unsqueeze(1)

            b = logit_tensor.shape[0]
            logits_np = logit_tensor.cpu().numpy()
            logits_store_single.append(logits_np)

            # Single-head labels
            if labels is not None:
                if isinstance(labels, dict):
                    # take any one key (e.g., the first) as the label source
                    first_label_head = next(iter(labels.keys()))
                    lab_val = labels[first_label_head]
                else:
                    lab_val = labels

                if torch.is_tensor(lab_val):
                    lab_np = lab_val.cpu().numpy()
                else:
                    lab_np = np.array(lab_val)

                labels_store_single.append(lab_np)

            batch_size = b

        if batch_size is not None:
            total_samples += batch_size

    if total_samples == 0:
        raise ValueError("deterministic_prediction: The provided DataLoader is empty.")

    # ------------------------------------------------------------------
    # Aggregate results into numpy arrays (mirroring monte_carlo_prediction)
    # ------------------------------------------------------------------
    if multi_head:
        all_logits: Dict[str, np.ndarray] = {}
        all_labels: Dict[str, np.ndarray] = {}

        for head_name in heads.keys():
            if len(logits_store[head_name]) > 0:
                all_logits[head_name] = np.concatenate(
                    logits_store[head_name], axis=0
                )
            else:
                all_logits[head_name] = np.zeros(
                    (0, heads[head_name]), dtype=np.float32
                )

            if len(labels_store[head_name]) > 0:
                all_labels[head_name] = np.concatenate(
                    labels_store[head_name], axis=0
                ).astype(np.int64)
            else:
                all_labels[head_name] = np.array([], dtype=np.int64)

        logging.info(
            "Deterministic evaluation finished (multi-head). "
            "Processed %d samples in total.",
            total_samples,
        )

    else:
        if len(logits_store_single) > 0:
            all_logits = np.concatenate(logits_store_single, axis=0)
            num_classes = all_logits.shape[1]
        else:
            num_classes = 0
            all_logits = np.zeros((0, num_classes), dtype=np.float32)

        if len(labels_store_single) > 0:
            all_labels = np.concatenate(labels_store_single, axis=0).astype(np.int64)
        else:
            all_labels = np.array([], dtype=np.int64)

        logging.info(
            "Deterministic evaluation finished (single-head). "
            "Processed %d samples in total.",
            total_samples,
        )

    # Optional TensorBoard logging of simple metadata
    if writer is not None and fold is not None:
        writer.add_scalar(
            f"Fold{fold}/Deterministic_Num_Samples",
            total_samples,
            global_step=fold,
        )

    return {
        "all_logits": all_logits,
        "all_labels": all_labels,
    }
