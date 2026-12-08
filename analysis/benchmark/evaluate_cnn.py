"""Re-evaluate the five fold checkpoints of a src/train.py run (CNN baselines) on the held-out test set.

Uses the run's saved config (metrics/<run>/config_snapshot.yaml) and writes
runs/benchmark/cnn_evaluation/evaluation_<run>/fold_<k>/evaluation_results.{json,csv}.

    python analysis/benchmark/evaluate_cnn.py --config metrics/<run>/config_snapshot.yaml --checkpoints <dir> --mc_iterations 1
"""
import argparse
import sys
import logging
import json
import numpy as np
import torch
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from scipy.stats import entropy

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "analysis")]

from main_utils.config import load_config
from main_utils.models_utils import get_bayesian_model
from main_utils.evaluation_utils import monte_carlo_prediction
from main_utils.train_utils import setup_device, load_hdf5_data
from main_utils.train_utils.split_data import split_data
from main_utils.datasets_utils import HDF5Dataset
from main_utils.helpers_utils import set_seed, convert_to_serializable
from main_utils.augmentations_utils import resolve_normalization

def create_simple_eval_transform(config):
    """
    Build the evaluation transform using the same model-specific mean/std/input_size
    resolution used at training time (see get_augmentation_pipeline.resolve_normalization),
    instead of hardcoding ImageNet stats. Foundation models such as CONCH, H-Optimus,
    and Midnight require different normalization and/or input resolution.

    For Vision (HF ViT), training uses ViTImageProcessor (mean/std 0.5) via for_vision,
    so this returns None and the caller should pass that processor instead.
    """
    if config.model.name.lower() == "vision":
        return None

    from torchvision import transforms
    mean, std, input_size = resolve_normalization(config)
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def create_vision_eval_processor():
    """Match training ViTImageProcessor (no hub download needed)."""
    from transformers import ViTImageProcessor
    return ViTImageProcessor(
        do_resize=True,
        size=224,
        do_normalize=True,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )

def calculate_uncertainty_metrics(softmax_samples: np.ndarray) -> dict:
    n_iter, n_samples, n_classes = softmax_samples.shape
    mean_probs = np.mean(softmax_samples, axis=0)
    confidence = np.max(mean_probs, axis=1)
    entropy_values = entropy(mean_probs.T)
    return {
        'confidence': {
            'values': confidence.tolist(),
            'mean': float(np.mean(confidence)),
            'std': float(np.std(confidence))
        },
        'entropy': {
            'values': entropy_values.tolist(),
            'mean': float(np.mean(entropy_values)),
            'std': float(np.std(entropy_values))
        }
    }

def calculate_per_class_accuracy(y_true, y_pred, num_classes):
    per_class_accuracy = {}
    for class_idx in range(num_classes):
        class_mask = (y_true == class_idx)
        if np.sum(class_mask) > 0:
            class_correct = np.sum((y_pred == y_true) & class_mask)
            class_total = np.sum(class_mask)
            per_class_accuracy[f'class_{class_idx}_accuracy'] = float(class_correct / class_total)
            per_class_accuracy[f'class_{class_idx}_support'] = int(class_total)
        else:
            per_class_accuracy[f'class_{class_idx}_accuracy'] = 0.0
            per_class_accuracy[f'class_{class_idx}_support'] = 0
    return per_class_accuracy

def save_comprehensive_csv(fold_results, output_path, num_classes):
    csv_data = []
    csv_data.append({'Section': 'Performance Metrics', 'Metric': 'Overall Accuracy', 'Value': fold_results['performance_metrics']['accuracy'], 'Details': ''})
    csv_data.append({'Section': 'Performance Metrics', 'Metric': 'Precision', 'Value': fold_results['performance_metrics']['precision'], 'Details': ''})
    csv_data.append({'Section': 'Performance Metrics', 'Metric': 'Recall', 'Value': fold_results['performance_metrics']['recall'], 'Details': ''})
    csv_data.append({'Section': 'Performance Metrics', 'Metric': 'F1-Score', 'Value': fold_results['performance_metrics']['f1_score'], 'Details': ''})
    csv_data.append({'Section': 'Performance Metrics', 'Metric': 'AUC', 'Value': fold_results['performance_metrics']['auc'], 'Details': ''})

    for class_idx in range(num_classes):
        acc_key = f'class_{class_idx}_accuracy'
        sup_key = f'class_{class_idx}_support'
        if acc_key in fold_results['per_class_accuracy']:
            csv_data.append({
                'Section': 'Per-Class Accuracy',
                'Metric': f'Class {class_idx} Accuracy',
                'Value': fold_results['per_class_accuracy'][acc_key],
                'Details': f"support={fold_results['per_class_accuracy'][sup_key]}"
            })

    for metric_name, metric_info in fold_results['uncertainty_metrics'].items():
        csv_data.append({
            'Section': 'Uncertainty Metrics',
            'Metric': metric_name,
            'Value': metric_info['mean'],
            'Details': f"std={metric_info['std']:.4f}"
        })

    csv_data.append({'Section': 'Training Info', 'Metric': 'Epochs (config)', 'Value': fold_results['training_info']['max_epochs'], 'Details': ''})
    csv_data.append({'Section': 'Test Set Info', 'Metric': 'Test Set Size', 'Value': fold_results['test_set_info']['test_set_size'], 'Details': ''})

    df = pd.DataFrame(csv_data)
    df.to_csv(output_path, index=False)

def evaluate_model_fixed(config_path, checkpoints_dir, folds=None, mc_iterations=None):
    config = load_config(config_path)
    device = setup_device(config)
    set_seed(config)

    # CLI override: config often has mc_iterations=1 (effectively one-shot).
    if mc_iterations is not None:
        config.training.mc_iterations = mc_iterations

    max_epochs = config.training.epochs

    # Output directory
    checkpoints_path = Path(checkpoints_dir)
    checkpoint_dir_name = checkpoints_path.name
    if checkpoint_dir_name.startswith('default_config'):
        suffix = checkpoint_dir_name.replace('default_config', '')
        eval_dir_name = f"evaluation{suffix}"
    else:
        eval_dir_name = f"evaluation_{checkpoint_dir_name}"
    from core.paths import study_dirs
    base_eval_path = study_dirs("benchmark")[0] / "cnn_evaluation"
    eval_dir = base_eval_path / eval_dir_name
    eval_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[logging.FileHandler(eval_dir / 'evaluation.log'), logging.StreamHandler()]
    )
    logger = logging.getLogger(__name__)

    logger.info(f"Starting evaluation for: {config.paths.run_name}")
    logger.info(f"Checkpoints: {checkpoints_dir}")
    logger.info(f"Results: {eval_dir}")
    logger.info(f"MC iterations: {config.training.mc_iterations} (dropout on)")

    # Load data and split
    try:
        data = load_hdf5_data(config)
        logger.info(f"load_hdf5_data returned {len(data)} items")

        all_idxs = data[0]          # indices
        all_lbls = data[1]          # labels (dict or array)
        all_wsis = data[2]          # wsi paths
        all_biopsy_ids = data[3]    # biopsy IDs
        all_stains_compressed = data[5]  # compressed stains (used by split_data)
        total = data[10]            # total samples

        logger.info(f"Total samples: {len(all_idxs)} loaded, HDF5 total: {total}")

        # Split data (returns: train_idx, train_lbl, test_idx, test_lbl, val_idx)
        split_result = split_data(
            all_idxs, all_lbls, all_wsis, all_biopsy_ids, all_stains_compressed, config
        )
        logger.info(f"split_data returned {len(split_result)} items")
        if len(split_result) == 5:
            train_indices, train_labels, test_indices, test_labels, val_indices = split_result
        else:
            raise ValueError(f"Unexpected split result length: {len(split_result)}")

        logger.info(f"Data split: train={len(train_indices)} test={len(test_indices)}")
        if len(test_indices) == 0:
            logger.error("Test indices is empty!")
            return

        if hasattr(test_indices, 'tolist'):
            test_indices = test_indices.tolist()
        original_count = len(test_indices)
        test_indices = [idx for idx in test_indices if idx < total]
        if len(test_indices) != original_count:
            logger.warning(f"Removed {original_count - len(test_indices)} out-of-bounds indices")
        logger.info(f"Final test indices: {len(test_indices)} samples")
        if len(test_indices) == 0:
            return

    except Exception as e:
        logger.error(f"Failed to load and split data: {e}")
        return

    # Find folds
    checkpoints_path = Path(checkpoints_dir)
    if folds is None:
        fold_files = list(checkpoints_path.glob("model_fold*.pt"))
        folds = [int(f.stem.split('fold')[-1]) for f in fold_files]

    all_results = {}
    for fold in folds:
        logger.info(f"=== Evaluating Fold {fold} ===")

        # Find checkpoint
        checkpoint_path = None
        for pattern in [f"model_fold{fold}.pt", f"*fold{fold}.pt"]:
            matches = list(checkpoints_path.glob(pattern))
            if matches:
                checkpoint_path = matches[0]
                break
        if not checkpoint_path:
            logger.warning(f"No checkpoint for fold {fold}")
            continue

        # Build model
        if config.model.multihead:
            heads = dict(zip(config.multihead.labels, config.multihead.num_classes))
        else:
            heads = {config.model.label: config.model.num_classes}

        model = get_bayesian_model(
            model_name=config.model.name,
            heads=heads,
            input_size=config.model.input_size,
            use_checkpointing=config.model.use_checkpointing,
            dropout_p=config.model.dropout_p,
            device=device,
            hf_model_id=getattr(config.model, "hf_model_id", None),
            fine_tune_last_n_blocks=getattr(config.model, "fine_tune_last_n_blocks", 0)
        )

        # Load checkpoint
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except Exception as e:
            logger.error(f"Failed to load checkpoint: {e}")
            continue

        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'model_state' in checkpoint:
            model.load_state_dict(checkpoint['model_state'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            try:
                model.load_state_dict(checkpoint)
            except:
                logger.error(f"Could not load checkpoint for fold {fold}")
                continue

        model.to(device)
        model.eval()

        # Create test dataset
        # Vision: HF processor (mean/std 0.5), same as training. Others: torchvision normalize.
        is_vision = config.model.name.lower() == "vision"
        simple_transform = create_simple_eval_transform(config)
        vision_processor = create_vision_eval_processor() if is_vision else None
        label_names = [config.model.label] if not config.model.multihead else config.multihead.labels

        try:
            test_dataset = HDF5Dataset(
                hdf5_file=config.paths.hdf5_path,
                indices=test_indices,
                transform=simple_transform,
                processor=vision_processor,
                for_vision=is_vision,
                cache_in_memory=config.HDF5Dataset.cache_in_memory,
                label_names=label_names
            )
            logger.info(f"Test dataset created with {len(test_dataset)} samples")
            sample_img, sample_label = test_dataset[0]
            logger.info(f"Sample access OK: image shape {sample_img.shape}, label type {type(sample_label)}")
        except Exception as e:
            logger.error(f"Failed to create test dataset: {e}")
            continue

        # Dataloader
        num_workers = getattr(config.data, 'num_workers', 1)
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=False
        )
        logger.info(f"Test dataloader created with {len(test_loader)} batches")

        # Monte Carlo evaluation (mc_dropout=True each iter; averages over n_iter)
        logger.info(
            "Starting Monte Carlo evaluation with n_iter=%d ...",
            config.training.mc_iterations,
        )
        try:
            mc_results = monte_carlo_prediction(
                model=model,
                dataloader=test_loader,
                device=device,
                n_iter=config.training.mc_iterations,
                fold=fold,
                heads=heads
            )
            logger.info("Monte Carlo evaluation completed")

            # Debug prints
            logger.info(f"mc_results keys: {list(mc_results.keys())}")
            logger.info(f"all_logits type: {type(mc_results['all_logits'])}")
            logger.info(f"all_labels type: {type(mc_results['all_labels'])}")
            if isinstance(mc_results['all_labels'], dict):
                logger.info(f"all_labels keys: {list(mc_results['all_labels'].keys())}")

        except Exception as e:
            logger.error(f"Monte Carlo prediction failed: {e}")
            import traceback; traceback.print_exc()
            continue

        # ---- Robust extraction of logits and labels ----
        all_logits = mc_results['all_logits']
        all_labels = mc_results['all_labels']

        # Determine head name (for single-head model, heads has exactly one key)
        head_name = list(heads.keys())[0]  # e.g., 'class' for single-head

        if isinstance(all_logits, dict):
            logits = all_logits[head_name]
        else:
            logits = all_logits

        if isinstance(all_labels, dict):
            labels = all_labels[head_name]
        else:
            labels = all_labels

        # Sanity check: ensure they are arrays
        if not hasattr(logits, 'shape') or not hasattr(labels, 'shape'):
            logger.error(f"logits or labels not arrays: logits type={type(logits)}, labels type={type(labels)}")
            continue

        logger.info(f"Logits shape: {logits.shape}, Labels shape: {labels.shape}")

        # Softmax and predictions
        softmax_samples = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        mean_predictions = np.mean(softmax_samples, axis=0)
        final_predictions = np.argmax(mean_predictions, axis=1)

        # Metrics
        accuracy = accuracy_score(labels, final_predictions)
        precision = precision_score(labels, final_predictions, average='weighted', zero_division=0)
        recall = recall_score(labels, final_predictions, average='weighted', zero_division=0)
        f1 = f1_score(labels, final_predictions, average='weighted', zero_division=0)

        try:
            if mean_predictions.shape[1] == 2:
                auc = roc_auc_score(labels, mean_predictions[:, 1])
            else:
                auc = roc_auc_score(labels, mean_predictions, multi_class='ovr')
        except Exception as e:
            logger.warning(f"Could not calculate AUC: {e}")
            auc = np.nan

        num_classes = config.model.num_classes
        per_class_accuracy = calculate_per_class_accuracy(labels, final_predictions, num_classes)
        uncertainty_metrics = calculate_uncertainty_metrics(softmax_samples)
        class_report = classification_report(labels, final_predictions, output_dict=True, zero_division=0)

        # Save outputs
        fold_eval_dir = eval_dir / f'fold_{fold}'
        fold_eval_dir.mkdir(parents=True, exist_ok=True)
        class_names = [f'Class {i}' for i in range(num_classes)]
        cm = confusion_matrix(labels, final_predictions)

        fold_results = {
            'fold': fold,
            'performance_metrics': {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1_score': float(f1),
                'auc': float(auc) if not np.isnan(auc) else 0.0,
            },
            'per_class_accuracy': per_class_accuracy,
            'classification_report': class_report,
            'uncertainty_metrics': uncertainty_metrics,
            'confusion_matrix': cm.tolist(),
            'training_info': {
                'max_epochs': max_epochs,
                'checkpoint_path': str(checkpoint_path)
            },
            'test_set_info': {
                'test_set_size': len(test_indices),
                'config_parameters': {
                    'test_size': config.training.test_size,
                    'seed': config.training.seed,
                    'mc_iterations': config.training.mc_iterations,
                }
            },
            'model_type': 'multihead' if isinstance(all_logits, dict) else 'singlehead'
        }
        if isinstance(all_logits, dict):
            fold_results['primary_head'] = head_name

        with open(fold_eval_dir / 'evaluation_results.json', 'w') as f:
            json.dump(convert_to_serializable(fold_results), f, indent=2)
        save_comprehensive_csv(fold_results, fold_eval_dir / 'evaluation_results.csv', num_classes)

        all_results[fold] = fold_results

        logger.info(f"Fold {fold} - Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
        for class_idx in range(num_classes):
            acc_key = f'class_{class_idx}_accuracy'
            sup_key = f'class_{class_idx}_support'
            if acc_key in per_class_accuracy:
                logger.info(f"  Class {class_idx}: {per_class_accuracy[acc_key]:.4f} (n={per_class_accuracy[sup_key]})")
        logger.info(f"Saved results to: {fold_eval_dir}")

    if all_results:
        logger.info("=" * 60)
        logger.info(f"Evaluation completed for {config.paths.run_name}")
        logger.info(f"Results saved to {eval_dir}")
        logger.info("=" * 60)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='Path to config file')
    parser.add_argument('--checkpoints', required=True, help='Checkpoints directory')
    parser.add_argument('--folds', type=int, nargs='+', help='Specific folds to evaluate')
    parser.add_argument(
        '--mc_iterations', type=int, default=None,
        help='Monte Carlo dropout iterations (overrides config.training.mc_iterations). '
             'Use >1 for proper MC; config default is often 1.'
    )
    args = parser.parse_args()
    try:
        evaluate_model_fixed(
            args.config, args.checkpoints, args.folds, mc_iterations=args.mc_iterations
        )
    except Exception as e:
        logging.error(f"Evaluation failed: {e}")
        raise
