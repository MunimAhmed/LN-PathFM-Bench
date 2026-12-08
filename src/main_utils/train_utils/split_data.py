# src/main_utils/train_utils/split_data.py

import logging
import numpy as np
from typing import Any, Dict, Tuple, Union, Set, List
from sklearn.model_selection import GroupShuffleSplit, train_test_split

def split_data(
    all_indices: np.ndarray,
    all_labels: Union[np.ndarray, Dict[str, np.ndarray]],
    all_wsis:    np.ndarray,
    all_biopsy_ids: Union[None, np.ndarray],
    all_stains:  np.ndarray,
    config: Any,
) -> Tuple[
    np.ndarray,
    Union[np.ndarray, Dict[str, np.ndarray]],
    np.ndarray,
    Union[np.ndarray, Dict[str, np.ndarray]],
    Union[None, List[Dict[str, Any]]],  # NEW: acm_splits
]:
    """
    Split dataset into train/validation and test sets.

    Split modes:
      - "wsi":
          Group-based split at the WSI level (no WSI overlap).
      - "biospy_id":
          Group-based split at the biopsy level (no biopsy overlap).
      - "wsi_omit_stain_<a>[_<b>[_<c>...]]":
          Same as "wsi" then omit all samples whose stain is in {a,b,c,...}
          from TRAIN/VAL ONLY. Examples:
            wsi_omit_stain_0
            wsi_omit_stain_0_1
            wsi_omit_stain_0_1_2
      - "biopsy_omit_stain_<a>[_<b>[_<c>...]]":
          Same as "biopsy" then omit all samples whose stain is in {a,b,c,...}
          from TRAIN/VAL ONLY. Examples:    
            biopsy_omit_stain_0
            biopsy_omit_stain_0_1
            biopsy_omit_stain_0_1_2
      - "patch":
          Flat split on patches using train_test_split.

    Honors config.model.multihead to split single- vs. multi-head labels.

    If config.ACM.activation is True:
      After producing the main test split the usual way, create four
      additional stain-specific subsets from the remaining TRAIN/VAL pool:
        - omit_1_2_3 (keep 0), omit_0_2_3 (keep 1),
          omit_0_1_3 (keep 2), omit_0_1_2 (keep 3)
      For each subset: 90% -> train_val of that subset, 10% -> residue.
      Returned via the extra fifth return value `acm_splits`.

    Returns:
        train_val_indices, train_val_labels, test_indices, test_labels, acm_splits
    """

    def _parse_group_and_omit(level: str) -> Tuple[str, Set[int]]:
        """
        Supported:
          - 'wsi'
          - 'biopsy'
          - 'patch'
          - 'wsi_omit_stain_0_1_2'
          - 'biopsy_omit_stain_0_1_2'
        Returns: (group_mode, omit_stains)
        """
        if level == "wsi":
            return "wsi", set()
        if level == "biopsy":
            return "biopsy", set()
        if level == "patch":
            return "patch", set()

        prefixes = [
            ("wsi_omit_stain_", "wsi"),
            ("biopsy_omit_stain_", "biopsy"),
        ]
        for prefix, mode in prefixes:
            if isinstance(level, str) and level.startswith(prefix):
                suffix = level[len(prefix):].strip()
                if not suffix:
                    raise ValueError(
                        f"[Data Splitting] Invalid split_level: missing suffix after '{prefix}'."
                    )
                stains: Set[int] = set()
                for part in suffix.split("_"):
                    try:
                        stains.add(int(part))
                    except ValueError:
                        raise ValueError(
                            f"[Data Splitting] Invalid stain id {part!r} in split_level {level!r}. "
                            "Use integers separated by underscores."
                        )
                return mode, stains

        raise ValueError(f"[Data Splitting] Unknown split_level: {level!r}")


    def _slice_labels(arr_like, pos):
        """Slice labels for single- or multi-head."""
        if not getattr(config.model, 'multihead', False):
            return arr_like[pos]
        return {h: a[pos] for h, a in arr_like.items()}

    def _group_aware_split(positions: np.ndarray, groups: np.ndarray, test_size: float, seed: int):
        """WSI-level split on a set of positions."""
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_pos_rel, test_pos_rel = next(gss.split(X=positions, groups=groups[positions]))
        return positions[train_pos_rel], positions[test_pos_rel]

    def _flat_split(positions: np.ndarray, test_size: float, seed: int):
        """Patch-level split on a set of positions."""
        train_pos_rel, test_pos_rel = train_test_split(
            positions, test_size=test_size, random_state=seed, shuffle=True
        )
        return train_pos_rel, test_pos_rel

    test_size   = config.training.test_size
    seed        = config.training.seed
    split_level = config.training.split_level

    group_mode, omit_stains = _parse_group_and_omit(split_level)
    effective_mode = group_mode  # now 'wsi' or 'biopsy' or 'patch'


    acm_splits: Union[None, List[Dict[str, Any]]] = None  # NEW

    try:
        if effective_mode in ("wsi", "biopsy"):
            # choose grouping vector
            if effective_mode == "wsi":
                groups_vec = all_wsis
            else:
                groups_vec = all_biopsy_ids

            # ----------------------------
            # 1) Group-based split on WSI
            # ----------------------------
            gss = GroupShuffleSplit(
                n_splits=1,
                test_size=test_size,
                random_state=seed
            )

            if not getattr(config.model, 'multihead', False):
                train_val_pos, test_pos = next(
                    gss.split(X=all_indices, y=all_labels, groups=groups_vec)
                )

                train_val_indices = all_indices[train_val_pos]
                test_indices      = all_indices[test_pos]
                train_val_labels  = all_labels[train_val_pos]
                test_labels       = all_labels[test_pos]

                train_val_pos_base = train_val_pos.copy()  # <-- capture base positions BEFORE any omit

                # define split_fn with named params
                def split_fn(positions, *, test_size, seed):
                    return _group_aware_split(positions, all_wsis, test_size, seed)
    
                # Omit stains from TRAIN/VAL only (if any)
                if omit_stains:
                    keep_mask = ~np.isin(all_stains[train_val_pos], list(omit_stains))
                    removed = int(np.size(keep_mask) - np.sum(keep_mask))
                    kept_pos = train_val_pos[keep_mask]

                    train_val_indices = all_indices[kept_pos]
                    train_val_labels  = all_labels[kept_pos]

                    logging.info(
                        f"[Data Splitting] Omitted stains={sorted(omit_stains)} from train/val. "
                        f"Removed {removed} samples; kept {np.sum(keep_mask)}."
                    )
                    if train_val_indices.size == 0:
                        raise ValueError(
                            "[Data Splitting] After omitting stains, train/val set is empty."
                        )

            else:
                # Multi-head: choose first head for y
                first_head = next(iter(all_labels))
                train_val_pos, test_pos = next(
                    gss.split(X=all_indices, y=all_labels[first_head], groups=groups_vec)
                )

                train_val_indices = all_indices[train_val_pos]
                test_indices      = all_indices[test_pos]

                train_val_labels = {
                    head: arr[train_val_pos]
                    for head, arr in all_labels.items()
                }
                test_labels = {
                    head: arr[test_pos]
                    for head, arr in all_labels.items()
                }

                if omit_stains:
                    keep_mask = ~np.isin(all_stains[train_val_pos], list(omit_stains))
                    removed = int(np.size(keep_mask) - np.sum(keep_mask))
                    kept_pos = train_val_pos[keep_mask]

                    train_val_indices = all_indices[kept_pos]
                    train_val_labels = {
                        head: arr[kept_pos]
                        for head, arr in all_labels.items()
                    }

                    logging.info(
                        f"[Data Splitting] Omitted stains={sorted(omit_stains)} from train/val. "
                        f"Removed {removed} samples; kept {np.sum(keep_mask)}."
                    )
                    if train_val_indices.size == 0:
                        raise ValueError(
                            "[Data Splitting] After omitting stains, train/val set is empty."
                        )

        elif effective_mode == "patch":
            # ----------------------------
            # 2) Flat train/test split on patches
            # ----------------------------
            positions = np.arange(len(all_indices))

            if not getattr(config.model, 'multihead', False):
                # Split POSITIONS, then slice arrays
                train_pos, test_pos = train_test_split(
                    positions,
                    test_size=test_size,
                    random_state=seed,
                    shuffle=True
                )
                train_val_indices = all_indices[train_pos]
                test_indices      = all_indices[test_pos]
                train_val_labels  = all_labels[train_pos]
                test_labels       = all_labels[test_pos]
            else:
                # Multi-head: already using positions (keep as you had)
                train_pos, test_pos = train_test_split(
                    positions,
                    test_size=test_size,
                    random_state=seed,
                    shuffle=True
                )
                train_val_indices = all_indices[train_pos]
                test_indices      = all_indices[test_pos]
                train_val_labels = {head: arr[train_pos] for head, arr in all_labels.items()}
                test_labels      = {head: arr[test_pos]  for head, arr in all_labels.items()}

            # Capture BASE positions BEFORE any omit (for ACM)
            train_val_pos_base = train_pos.copy()

            # Provide a named-arg split_fn for ACM (flat mode)
            def split_fn(positions, *, test_size, seed):
                return _flat_split(positions, test_size, seed)

            if omit_stains:
                logging.warning(
                    "[Data Splitting] Stain omission specified but only supported with WSI-level "
                    "splitting. No stain omission applied for 'patch' mode."
                )

        else:
            raise ValueError(f"[Data Splitting] Unknown split_level: {split_level!r}")

        # ----------------------------------------------------------------------
        # 2b) ACM curriculum-style stain subsets (after main test split)
        # ----------------------------------------------------------------------
        if getattr(getattr(config, 'ACM', object()), 'activation', False):
            # Use PRE-OMIT base positions so ACM has full stain coverage
            train_val_positions = train_val_pos_base

            acm_splits = []
            residue_frac = 0.10

            def _unique_preserve_order(arr: np.ndarray) -> np.ndarray:
                seen = set()
                out = []
                for x in arr:
                    if x not in seen:
                        seen.add(x)
                        out.append(x)
                return np.array(out, dtype=arr.dtype)

            acm_omit_sets = [
                (1, 2, 3),  # keep 0
                (0, 2, 3),  # keep 1
                (0, 1, 3),  # keep 2
                (0, 1, 2),  # keep 3
            ]

            carry_positions = np.array([], dtype=int)

            for i, omit_tuple in enumerate(acm_omit_sets):
                # Base pool: keep only the stain not in omit_tuple
                base_keep_mask = ~np.isin(all_stains[train_val_positions], list(omit_tuple))
                base_positions = train_val_positions[base_keep_mask]

                # Augment with previous residue BEFORE partitioning
                if carry_positions.size:
                    augmented_positions = _unique_preserve_order(
                        np.concatenate([base_positions, carry_positions])
                    )
                else:
                    augmented_positions = base_positions

                if augmented_positions.size == 0:
                    logging.warning(f"[ACM] Subset {i+1} omit={omit_tuple} produced empty augmented pool.")
                    empty_idx = np.array([], dtype=all_indices.dtype)
                    empty_pos = np.array([], dtype=int)
                    acm_splits.append({
                        "omit": tuple(omit_tuple),
                        "train_val_indices": empty_idx,
                        "train_val_labels": _slice_labels(all_labels, empty_pos),
                        "residue_indices": empty_idx,
                        "residue_labels": _slice_labels(all_labels, empty_pos),
                    })
                    carry_positions = empty_pos
                    continue

                # 90/10 split with NAMED args (matches split_fn signature)
                train_pos_sub, residue_pos_sub = split_fn(
                    augmented_positions, test_size=residue_frac, seed=seed + i + 1
                )

                acm_train_indices = all_indices[train_pos_sub]
                acm_resid_indices = all_indices[residue_pos_sub]
                acm_train_labels  = _slice_labels(all_labels, train_pos_sub)
                acm_resid_labels  = _slice_labels(all_labels, residue_pos_sub)

                logging.info(
                    f"[ACM] Subset {i+1}: omit={omit_tuple} | "
                    f"augmented={len(augmented_positions)} | "
                    f"train={len(acm_train_indices)} | residue={len(acm_resid_indices)}"
                )

                acm_splits.append({
                    "omit": tuple(omit_tuple),
                    "train_val_indices": acm_train_indices,
                    "train_val_labels": acm_train_labels,
                    "residue_indices": acm_resid_indices,
                    "residue_labels": acm_resid_labels,
                })

                carry_positions = residue_pos_sub

    except Exception as e:
        logging.error(f"[Data Splitting] Error during data split: {e}", exc_info=True)
        raise

    # ----------------------------
    # 3) Sanity check: no overlap
    # ----------------------------
    if set(train_val_indices).intersection(test_indices):
        msg = "Train/Val and test index sets overlap!"
        logging.error(f"[Data Splitting] {msg}")
        raise ValueError(msg)

    # ----------------------------
    # 4) Log split summary
    # ----------------------------
    logging.info(f"[Data Splitting] split_level                      : {split_level}")
    logging.info(f"[Data Splitting] Total samples before omitting    : {len(all_indices)}")
    logging.info(f"[Data Splitting] Total samples after omitting     : {len(train_val_indices) + len(test_indices)}")
    logging.info(f"[Data Splitting] Train/Val samples                : {len(train_val_indices)}")
    logging.info(f"[Data Splitting] Test samples                     : {len(test_indices)}")
    if omit_stains:
        logging.info(f"[Data Splitting] Omitted stains                 : {sorted(omit_stains)} (train/val only)")
    if acm_splits is not None:
        for j, s in enumerate(acm_splits, 1):
            logging.info(
                f"[ACM] #{j} omit={s['omit']} | train_val={len(s['train_val_indices'])} | residue={len(s['residue_indices'])}"
            )

    return train_val_indices, train_val_labels, test_indices, test_labels, acm_splits
