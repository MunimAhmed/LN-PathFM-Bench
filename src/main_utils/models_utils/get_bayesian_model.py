# src/main_utils/models_utils/get_bayesian_model.py

import torch
import timm
import torch.nn as nn
from typing import Optional, Dict
from torchvision.models import (
    resnet18, ResNet18_Weights,
    resnet34, ResNet34_Weights,
    resnet50, ResNet50_Weights,
    resnet101, ResNet101_Weights,
    resnet152, ResNet152_Weights,
    densenet121, DenseNet121_Weights,
    densenet169, DenseNet169_Weights,
    densenet201, DenseNet201_Weights
)

from main_utils.models_utils import (
    BayesianVisionTransformer,
    BayesianModel,
    BayesianMultiHeadModel,
    BayesianMultiHeadVisionTransformer
)

from main_utils.models_utils.phikon_model import get_phikon_model
from main_utils.models_utils.uni_model import get_uni2_model  
from main_utils.models_utils.hoptimus_model import get_hoptimus_model
from main_utils.models_utils.hoptimus1_model import get_hoptimus1_model
from main_utils.models_utils.virchow2_model import get_virchow2_model
from main_utils.models_utils.prov_gigapath_model import get_prov_gigapath_model
from main_utils.models_utils.baseline_vit_model import get_baseline_vit_model
from main_utils.models_utils.midnight_model import get_midnight_model
from main_utils.models_utils.gpfm_model import get_gpfm_model
from main_utils.models_utils.conch_model import get_conch_model
from main_utils.models_utils.mstar_model import get_mstar_model
from main_utils.models_utils.hibou_model import get_hibou_model


def get_bayesian_model(
    model_name: str,
    heads: Dict[str, int],
    input_size: int = 224,
    use_checkpointing: bool = False,
    dropout_p: float = 0.5,
    device: Optional[torch.device] = None,
    #  ADD: Phikon-specific args
    hf_model_id: Optional[str] = None,
    fine_tune_last_n_blocks: int = 0,
) -> nn.Module:
    """
    Factory for Bayesian models with various backbones and multi-head outputs.

    Args:
        model_name (str): One of:
            - 'vision' (Vision Transformer)
            - torchvision ResNets / DenseNets: 'resnet18', ..., 'densenet201'
            - timm models: 'densenet264d', 'efficientnet_b0', 'resnext50_32x4d', 'regnety_8gf', etc.
        heads (Dict[str,int]): Mapping head-name ? number of output classes for that head.
        input_size (int): Input image size (only used for ViT).
        use_checkpointing (bool): Enable gradient checkpointing for CNN backbones.
        dropout_p (float): Dropout probability for MC Dropout.
        device (torch.device, optional): Device to move the model to.

    Returns:
        nn.Module: A BayesianModel or BayesianMultiHeadModel instance.
    """

    # --- Predefined map for torchvision ResNets & DenseNets (weights + feature dims)
    model_map = {
        'resnet18':    (resnet18,    ResNet18_Weights.IMAGENET1K_V1,  512),
        'resnet34':    (resnet34,    ResNet34_Weights.IMAGENET1K_V1,  512),
        'resnet50':    (resnet50,    ResNet50_Weights.IMAGENET1K_V1, 2048),
        'resnet101':   (resnet101,   ResNet101_Weights.IMAGENET1K_V1, 2048),
        'resnet152':   (resnet152,   ResNet152_Weights.IMAGENET1K_V1, 2048),
        'densenet121': (densenet121, DenseNet121_Weights.IMAGENET1K_V1,1024),
        'densenet169': (densenet169, DenseNet169_Weights.IMAGENET1K_V1,1664),
        'densenet201': (densenet201, DenseNet201_Weights.IMAGENET1K_V1,1920),
    }

    name = model_name.lower()

    # ------------------------
    # 0) Phikon (HF model)
    # ------------------------
    if name == "phikon":
        if hf_model_id is None:
            hf_model_id = "owkin/phikon-v2"

        model = get_phikon_model(
            model_name=hf_model_id.strip(),        #  this goes into AutoModel.from_pretrained()
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    

    # ------------------------
    # 0) Uni2 (HF model)
    # ------------------------
    elif name in ["uni", "uni2"]:
        model = get_uni2_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    # ------------------------
    # 0) Hoptimus (HF model)
    # ------------------------
    elif name in ["hoptimus", "h-optimus-0"]:
        model = get_hoptimus_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    # ------------------------
    # 0) Hoptimus1 (HF model)
    # ------------------------
    elif name in ["hoptimus1", "h-optimus-1"]:
        model = get_hoptimus1_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
            # Optionally pass local_weights_dir if you have a local copy
        )    
    # ------------------------
    # 0) virchow2 (HF model)
    # ------------------------
    elif name in ["virchow", "virchow2"]:
        model = get_virchow2_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    # ------------------------
    # 0) Prov-Gigapath (HF model)
    # ------------------------
    elif name in ["prov_gigapath", "prov-gigapath"]:
        model = get_prov_gigapath_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )

   
    # ------------------------
    # 0) Midnight_12k (HF model)
    # ------------------------
    elif name == "midnight":
        model = get_midnight_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )

    # ------------------------
    # 0) GPFM (HF model)
    # ------------------------
    elif name == "gpfm":
        model = get_gpfm_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    
    # ------------------------
    # 0) CONCH (HF model)
    # ------------------------
    elif name == "conch":
        model = get_conch_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
            # optional: pass your HF token if needed
            # hf_auth_token=os.environ.get("HF_TOKEN"),
        )
    # Inside get_bayesian_model, after other branches:
    elif name == "glopath":
        from main_utils.models_utils.glopath_model import get_glopath_model
        model = get_glopath_model(
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
            input_size=input_size,
        )
    elif name == "mstar":
        model = get_mstar_model(
            model_name=model_name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    elif name in ["hibou", "hibou-l", "hibou_l"]:
        if hf_model_id is None:
            hf_model_id = "histai/hibou-L"
        model = get_hibou_model(
            model_name=hf_model_id.strip(),
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    # --------------------------------------------------------------------------
    # Baseline: ViT-L/16 (Phikon/mSTAR), ViT-H/14 (UNI2/Virchow), ViT-g/14 (H-Optimus/GigaPath/Midnight)
    # --------------------------------------------------------------------------
    elif name in ["vit_large_baseline", "vit_huge_baseline", "vit_giant_baseline",
                  "vit_base_mae", "vit_huge_mae", "vit_tiny_augreg"]:
        model = get_baseline_vit_model(
            model_name=name,
            heads=heads,
            dropout_p=dropout_p,
            fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
        )
    # ------------------------
    # 1) Vision Transformer
    # ------------------------
    elif name == 'vision':
        # Same pattern as the other backbones: pretrained timm ViT, frozen backbone
        # + MLP head, optional last-N-block unfreeze. hf_model_id overrides the timm id.
        if len(heads) == 1:
            num_cls = next(iter(heads.values()))
            model = BayesianVisionTransformer(
                num_classes=num_cls,
                dropout_p=dropout_p,
                fine_tune_last_n_blocks=int(fine_tune_last_n_blocks),
                model_id=hf_model_id,
                input_size=input_size,
            )
        else:
            model = BayesianMultiHeadVisionTransformer(
                input_size=input_size,
                heads=heads,
                dropout_p=dropout_p
                )

    # -----------------------------------------
    # 2) torchvision ResNet / DenseNet backbones
    # -----------------------------------------
    elif name in model_map:
        base_fn, weights, feat_dim = model_map[name]
        base = base_fn(weights=weights)

        # Remove the original classifier so backbone returns raw features
        if 'resnet' in name:
            base.fc = nn.Identity()
        else:  # densenet
            base.classifier = nn.Identity()

        # Choose single-head vs. multi-head wrapper
        if len(heads) == 1:
            num_cls = next(iter(heads.values()))
            model = BayesianModel(
                base_model=base,
                feature_dim=feat_dim,
                num_classes=num_cls,
                dropout_p=dropout_p
            )
        else:
            model = BayesianMultiHeadModel(
                base_model=base,
                feature_dim=feat_dim,
                heads=heads,
                dropout_p=dropout_p
            )

    # -----------------------------------------
    # 3) timm DenseNet-264 (“densenet264d”)
    # -----------------------------------------
    elif name == 'densenet264d':
        try:
            base = timm.create_model('densenet264d', pretrained=True)
        except RuntimeError as e:
            if 'No pretrained weights exist' in str(e):
                print("Warning: initializing densenet264d randomly (no pretrained weights).")
                base = timm.create_model('densenet264d', pretrained=False)
            else:
                raise

        # Remove classifier to get features
        in_feats = base.classifier.in_features
        base.classifier = nn.Identity()

        Wrapper = BayesianModel if len(heads)==1 else BayesianMultiHeadModel
        args = {
            'base_model': base,
            'feature_dim': in_feats,
            'dropout_p': dropout_p
        }
        if len(heads) == 1:
            args['num_classes'] = next(iter(heads.values()))
        else:
            args['heads'] = heads
        model = Wrapper(**args)

    # -----------------------------------------
    # 3b) timm MobileNetV3 (tiny CNN): features after conv_head (1024-d)
    # -----------------------------------------
    elif name.startswith('mobilenetv3'):
        base = timm.create_model(name, pretrained=True)
        in_feats = base.classifier.in_features
        base.classifier = nn.Identity()
        Wrapper = BayesianModel if len(heads) == 1 else BayesianMultiHeadModel
        args = {'base_model': base, 'feature_dim': in_feats, 'dropout_p': dropout_p}
        if len(heads) == 1:
            args['num_classes'] = next(iter(heads.values()))
        else:
            args['heads'] = heads
        model = Wrapper(**args)

    # -----------------------------------------
    # 4) timm EfficientNets
    # -----------------------------------------
    elif name.startswith('efficientnet'):
        try:
            base = timm.create_model(name, pretrained=True)
        except RuntimeError as e:
            if 'No pretrained weights exist' in str(e):
                print(f"Warning: initializing {name} randomly (no pretrained weights).")
                base = timm.create_model(name, pretrained=False)
            else:
                raise

        in_feats = base.classifier.in_features
        base.classifier = nn.Identity()

        Wrapper = BayesianModel if len(heads)==1 else BayesianMultiHeadModel
        args = {
            'base_model': base,
            'feature_dim': in_feats,
            'dropout_p': dropout_p
        }
        if len(heads) == 1:
            args['num_classes'] = next(iter(heads.values()))
        else:
            args['heads'] = heads
        model = Wrapper(**args)

    # -----------------------------------------
    # 5) timm ResNeXt / RegNetY families
    # -----------------------------------------
    elif name.startswith('resnext') or name.startswith('regnety'):
        base = timm.create_model(name, pretrained=True)

        # Find and replace classifier layer to get feature dim
        if hasattr(base, 'fc'):
            in_feats = base.fc.in_features
            base.fc = nn.Identity()
        elif hasattr(base, 'classifier'):
            in_feats = base.classifier.in_features
            base.classifier = nn.Identity()
        elif hasattr(base, 'head') and hasattr(base.head, 'fc'):
            in_feats = base.head.fc.in_features
            base.head.fc = nn.Identity()
        else:
            raise ValueError(f"Cannot locate classifier on {name}")

        Wrapper = BayesianModel if len(heads)==1 else BayesianMultiHeadModel
        args = {
            'base_model': base,
            'feature_dim': in_feats,
            'dropout_p': dropout_p
        }
        if len(heads) == 1:
            args['num_classes'] = next(iter(heads.values()))
        else:
            args['heads'] = heads
        model = Wrapper(**args)

    # ------------------------
    # 6) Unsupported model
    # ------------------------
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # Move to device if specified
    if device:
        model.to(device)

    return model
