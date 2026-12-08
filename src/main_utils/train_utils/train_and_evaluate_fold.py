#src/main_utils/train_utils/train_and_evaluate_fold.py

import copy
import logging
import time
from os.path import join
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from main_utils.datasets_utils import HDF5Dataset
from main_utils.evaluation_utils import monte_carlo_prediction, deterministic_prediction
from main_utils.hyperparameters_utils import (
    initialize_loss_function,
    initialize_optimizer,
    initialize_scheduler,
)
from main_utils.models_utils import get_bayesian_model
from main_utils.train_utils.dataloader_utils import create_dataloader_from_dataset
from main_utils.train_utils.trainer_utils import run_training_fold


def train_and_evaluate_fold(
    config: Any,
    fold: int,
    train_val_indices: np.ndarray,
    train_val_labels: np.ndarray,
    device: torch.device,
    transform_for_train: Optional[Any],
    transform_for_val: Optional[Any],
    processor: Optional[Any],
    for_vision: bool,
    checkpoint_data: Optional[Dict[str, Any]],
    checkpoints_dir: str,
    writer: Optional[SummaryWriter],
    scaler: Optional[GradScaler],
    test_loader: DataLoader,
    full_dataset: HDF5Dataset,
    next_train_val_indices: Optional[np.ndarray] = None,
    next_train_val_labels: Optional[Any] = None,
) -> Tuple[nn.Module, Any, Any, Dict[str, Any]]:
    """
    Train and evaluate a single cross-validation fold.

    This function is responsible for:
      1. Creating a train/validation split for the current fold.
      2. Building DataLoaders for training and validation.
      3. Initializing the (Bayesian) model and its heads.
      4. Configuring loss functions, optimizer, and scheduler.
      5. Optionally resuming state from a checkpoint.
      6. Running the training loop for this fold.
      7. Evaluating the trained model on the test set using either:
           - Monte Carlo dropout sampling, or
           - Deterministic forward passes.

    Returns
    -------
    model:
        The trained model for this fold.
    optimizer:
        The optimizer after training.
    scheduler:
        The learning rate scheduler after training.
    metrics_for_fold:
        Dictionary of metrics and evaluation outputs for this fold.
    """
    logging.info("[Fold %d] Starting training and evaluation.", fold)

    # ----------------------------------------------------------------------
    # 1) Build train/validation indices for the current fold
    # ----------------------------------------------------------------------
    if getattr(config.model, 'multihead', False):
        # For multi-head, stratify by the primary head's labels
        primary_head = config.multihead.labels[0]
        stratify_y = train_val_labels[primary_head]
    else:
        stratify_y = train_val_labels

    n_splits = int(getattr(config.training, 'folds', 1))

    if n_splits >= 2:
        if getattr(config.training, 'fold_grouping', 'patch') == 'biopsy':
            # Keep every biopsy entirely in train or validation.
            import h5py
            from sklearn.model_selection import StratifiedGroupKFold
            with h5py.File(config.paths.hdf5_path, 'r') as f:
                all_biopsies = f['meta']['biopsy_id'][:]
            groups = all_biopsies[np.asarray(train_val_indices)]
            skf = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=config.training.seed,
            )
            splits = list(skf.split(train_val_indices, stratify_y, groups))
            tr_b = set(groups[splits[fold - 1][0]]); va_b = set(groups[splits[fold - 1][1]])
            assert tr_b.isdisjoint(va_b), 'biopsy leaked between train and validation folds'
            logging.info("[Fold %d] Biopsy-grouped folds: %d train / %d validation biopsies.",
                         fold, len(tr_b), len(va_b))
        else:
            skf = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=config.training.seed,
            )
            splits = list(skf.split(train_val_indices, stratify_y))

        try:
            train_idx, val_idx = splits[fold - 1]
        except IndexError as e:
            logging.error("[Fold %d] Invalid fold index: %s", fold, e)
            raise
    else:
        # Single-fold mode: use train_test_split to create one stratified train/val split
        val_split = float(getattr(config.training, 'val_split', 0.15))
        if not (0.0 < val_split < 1.0):
            logging.warning(
                "Invalid config.training.val_split=%.3f; falling back to 0.15.",
                val_split,
            )
            val_split = 0.15

        all_indices = np.arange(len(train_val_indices))
        try:
            train_idx, val_idx = train_test_split(
                all_indices,
                test_size=val_split,
                stratify=stratify_y,
                random_state=config.training.seed,
            )
            logging.info(
                "[Fold %d] Single-fold mode: created validation split with val_split=%.3f.",
                fold,
                val_split,
            )
        except Exception as e:
            logging.error("[Fold %d] train_test_split failed: %s", fold, e)
            raise

    current_train_indices = train_val_indices[train_idx]
    current_val_indices = train_val_indices[val_idx]

    logging.info(
        "[Fold %d] Train size: %d, Validation size: %d.",
        fold,
        len(current_train_indices),
        len(current_val_indices),
    )

    # ----------------------------------------------------------------------
    # 2) Build DataLoaders for this fold
    # ----------------------------------------------------------------------
    train_loader = create_dataloader_from_dataset(
        dataset=full_dataset,
        indices=current_train_indices,
        config=config,
        loader_type='train',
        dataset_transform=transform_for_train,
        processor=processor,
        for_vision=for_vision,
    )
    val_loader = create_dataloader_from_dataset(
        dataset=full_dataset,
        indices=current_val_indices,
        config=config,
        loader_type='validate',
        dataset_transform=transform_for_val,
        processor=processor,
        for_vision=for_vision,
    )

    # ----------------------------------------------------------------------
    # 3) Determine model heads and initialize the model
    # ----------------------------------------------------------------------
    if getattr(config.model, 'multihead', False):
        # Multi-head: map each head name to its number of classes
        heads = dict(zip(config.multihead.labels, config.multihead.num_classes))
    else:
        # Single-head configuration
        head_name = config.model.label
        heads = {head_name: config.model.num_classes}

    model = get_bayesian_model(
        model_name=config.model.name,
        heads=heads,
        input_size=config.model.input_size,
        use_checkpointing=config.model.use_checkpointing,
        dropout_p=config.model.dropout_p,
        device=device,
    ).to(device, memory_format=torch.channels_last)

    
    # ✅ Log what we are about to build (helps debug YAML loading)
    logging.info(
        f"[Fold {fold}] Building model: name={config.model.name}, "
        f"hf_model_id={getattr(config.model, 'hf_model_id', None)}, "
        f"fine_tune_last_n_blocks={getattr(config.model, 'fine_tune_last_n_blocks', 0)}, "
        f"multihead={getattr(config.model, 'multihead', False)}"
    )

    # ✅ FIX: pass hf_model_id and fine_tune_last_n_blocks for Phikon
    model = get_bayesian_model(
        model_name=config.model.name,
        heads=heads,
        input_size=config.model.input_size,
        use_checkpointing=config.model.use_checkpointing,
        dropout_p=config.model.dropout_p,
        device=device,

        # ✅ Added (safe for non-Phikon configs)
        hf_model_id=getattr(config.model, "hf_model_id", None),
        fine_tune_last_n_blocks=getattr(config.model, "fine_tune_last_n_blocks", 0),
    ).to(device, memory_format=torch.channels_last)

    # ----------------------------------------------------------------------
    # 4) Initialize per-head loss functions and their weights
    # ----------------------------------------------------------------------
    criterions: Dict[str, nn.Module] = {}
    loss_weights: Dict[str, float] = {}

    if getattr(config.model, 'multihead', False):
        labels = config.multihead.labels
        loss_funcs = config.multihead.loss_functions
        weights = config.multihead.loss_weights

        if not (len(labels) == len(loss_funcs) == len(weights)):
            raise ValueError(
                "multihead.labels, loss_functions, and loss_weights lengths must match."
            )

        for head, lf_name, w in zip(labels, loss_funcs, weights):
            tmp_cfg = copy.copy(config)
            tmp_cfg.loss_function = lf_name
            criterions[head] = initialize_loss_function(tmp_cfg, device)
            loss_weights[head] = w
    else:
        head_name = next(iter(heads))
        criterions[head_name] = initialize_loss_function(config, device)
        loss_weights[head_name] = 1.0

    # ----------------------------------------------------------------------
    # 5) Initialize optimizer and scheduler
    # ----------------------------------------------------------------------
    optimizer = initialize_optimizer(config, model, device)
    scheduler = initialize_scheduler(config, optimizer, train_loader)
    logging.info("[Fold %d] Model, optimizer, scheduler, and losses initialized.", fold)

    # ----------------------------------------------------------------------
    # 6) Optionally resume from checkpoint
    # ----------------------------------------------------------------------
    if checkpoint_data and fold == checkpoint_data.get('fold', 0) + 1:
        try:
            model.load_state_dict(checkpoint_data['model_state_dict'])
            optimizer.load_state_dict(checkpoint_data['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint_data['scheduler_state_dict'])
            if scaler and checkpoint_data.get('scaler_state_dict'):
                scaler.load_state_dict(checkpoint_data['scaler_state_dict'])
            logging.info("[Fold %d] Resumed state from checkpoint.", fold)
        except Exception as e:
            logging.error("[Fold %d] Checkpoint resume failed: %s", fold, e)
            raise

    # ----------------------------------------------------------------------
    # 7) Train for this fold
    # ----------------------------------------------------------------------
    start_time = time.time()
    try:
        metrics_for_fold = run_training_fold(
            config=config,
            fold=fold,
            model=model,
            device=device,
            train_loader=train_loader,
            val_loader=val_loader,
            criterions=criterions,
            loss_weights=loss_weights,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            writer=writer,
            output_path_model=join(checkpoints_dir, config.paths.output_path_model),
        )
    except Exception as e:
        logging.error("[Fold %d] Training failed: %s", fold, e)
        raise

    if metrics_for_fold.get('num_epochs_trained', 0) == 0:
        logging.error(
            "[Fold %d] No training epochs completed; aborting evaluation.", fold
        )
        raise RuntimeError(
            f"[Fold {fold}] Training did not complete any epochs."
        )

    elapsed_min = (time.time() - start_time) / 60
    logging.info(
        "[Fold %d] Training completed in %.2f minutes.",
        fold,
        elapsed_min,
    )

    # ----------------------------------------------------------------------
    # 8) Evaluate on the test set (MC dropout or deterministic inference)
    # ----------------------------------------------------------------------
    use_mc_dropout = bool(getattr(config.training, 'use_mc_dropout', True))
    try:
        if use_mc_dropout:
            n_iter = int(getattr(config.training, 'mc_iterations', 1))
            logging.info(
                "[Fold %d] Running Monte Carlo dropout evaluation with n_iter=%d.",
                fold,
                n_iter,
            )
            test_results = monte_carlo_prediction(
                model=model,
                dataloader=test_loader,
                device=device,
                n_iter=n_iter,
                writer=writer,
                fold=fold,
                heads=heads,
            )
        else:
            logging.info(
                "[Fold %d] Running deterministic evaluation (dropout disabled).",
                fold,
            )
            test_results = deterministic_prediction(
                model=model,
                dataloader=test_loader,
                device=device,
                heads=heads,
                writer=writer,
                fold=fold,
            )

        metrics_for_fold['all_testing_dict'] = test_results

    except Exception as e:
        logging.error("[Fold %d] Evaluation failed: %s", fold, e)
        raise

    logging.info("[Fold %d] Training and evaluation finished successfully.", fold)
    return model, optimizer, scheduler, metrics_for_fold
