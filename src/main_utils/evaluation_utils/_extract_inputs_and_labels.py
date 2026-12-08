# src/main_utils/evaluation_utils/_extract_inputs_and_labels.py

import logging
from typing import Any, Dict, Tuple, Union, Optional

import torch


def _extract_inputs_and_labels(batch: Any, heads: Dict[str, int]):
    """
    Extract the input tensor(s) and label(s) from a DataLoader batch.

    Supported batch formats
    -----------------------
    1. Tuple/list:
        (inputs, labels, *rest)
    2. Dict:
        - Inputs under one of:
            'inputs', 'input', 'images', 'image', 'data', 'x', 'features'
        - Labels under one of:
            'labels', 'targets', 'label', 'y'
        - Multi-head labels can also be stored per-head:
            {head_name_1: labels_1, head_name_2: labels_2, ...}
    3. Fallback:
        If no obvious structure is found, the entire batch is returned as
        inputs and labels=None.

    Returns
    -------
    inputs:
        Object to be passed directly to the model (usually a tensor or a dict of tensors).
    labels:
        None, a tensor, or a dict mapping head_name -> tensor for multi-head setups.
    """
    # Tuple/list style: (inputs, labels, ...)
    if isinstance(batch, (tuple, list)) and len(batch) >= 1:
        inputs = batch[0]
        labels = batch[1] if len(batch) >= 2 else None
        return inputs, labels

    # Dict style
    if isinstance(batch, dict):
        # Candidate input keys in priority order
        input_keys = ['inputs', 'input', 'images', 'image', 'data', 'x', 'features']
        inputs = None

        for k in input_keys:
            if k in batch:
                inputs = batch[k]
                break

        # Fallback: pick the first tensor that is unlikely to be a label
        if inputs is None:
            for k, v in batch.items():
                if torch.is_tensor(v) and k.lower() not in ('labels', 'label', 'targets', 'y', 'head'):
                    inputs = v
                    break

        # Labels: look for dict-of-heads or common label keys
        labels = None
        if 'labels' in batch:
            labels = batch['labels']
        else:
            label_keys = ['targets', 'label', 'y']
            for k in label_keys:
                if k in batch:
                    labels = batch[k]
                    break

        # If no generic label key is found, try per-head keys (for multi-head setups)
        if labels is None and isinstance(heads, dict):
            found = {}
            for head in heads.keys():
                if head in batch:
                    found[head] = batch[head]
            if found:
                labels = found

        if inputs is None:
            logging.warning("Could not determine input tensor(s) from batch dictionary.")

        return inputs, labels

    # Unexpected format: return entire batch as inputs, no labels
    logging.warning(
        "Received batch with unrecognized format (%s). "
        "Treating the entire batch as inputs and labels=None.",
        type(batch).__name__,
    )
    return batch, None
