import numpy as np
import torchvision.transforms
from torch.utils.data import Dataset
from PIL import Image
import torch
import logging

logger = logging.getLogger(__name__)

class TransformWrapper(Dataset):
    """
    Dataset wrapper that applies preprocessing to images and converts labels to tensors.

    Wraps a base_dataset which yields (image, label) pairs, where:
      - image can be a PIL.Image or NumPy array
      - label can be a scalar, array, or dict of scalars/arrays

    Parameters:
        base_dataset: Dataset returning (img, label)
        transform:   Albumentations-style transform (callable that accepts image=np.array)
                     or torchvision.transforms.Compose
        processor:   HuggingFace vision processor (e.g., ViTFeatureExtractor)
        for_vision:  If True, use 'processor' instead of 'transform'
    """
    def __init__(self, base_dataset, transform=None, processor=None, for_vision=False):
        self.base_dataset = base_dataset
        self.transform     = transform
        self.processor     = processor
        self.for_vision    = for_vision

    def __len__(self):
        """Return total samples from the wrapped dataset."""
        return len(self.base_dataset)

    def _to_pil_image(self, arr):
        """
        Convert a numpy array to a PIL Image, handling various shapes and data types.
        """
        # Ensure data type is uint8 (0-255)
        if arr.dtype.kind == 'f':
            arr = (arr * 255).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)

        # Handle shape
        if arr.ndim == 2:
            # Grayscale image (H, W)
            return Image.fromarray(arr, mode='L')
        elif arr.ndim == 3:
            # Possible shapes: (C, H, W), (H, W, C), (1, 1, N)
            if arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
                # Assume (C, H, W) -> transpose to (H, W, C)
                arr = arr.transpose(1, 2, 0)
            # Now arr is (H, W, C)
            if arr.shape[2] == 1:
                # Single channel -> convert to 2D grayscale
                arr = arr.squeeze(axis=2)
                return Image.fromarray(arr, mode='L')
            elif arr.shape[2] == 3:
                return Image.fromarray(arr, mode='RGB')
            elif arr.shape[2] == 4:
                return Image.fromarray(arr, mode='RGBA')
            # Special case: shape (1,1,N) - treat as 1D array
            if arr.shape[0] == 1 and arr.shape[1] == 1:
                arr = arr.reshape(-1)           # shape (N,)
                # Assume it's a grayscale image with width N and height 1
                arr = arr.reshape(1, -1)
                return Image.fromarray(arr, mode='L')
        # If all else fails, try PIL's fromarray directly (may raise)
        return Image.fromarray(arr)

    def __getitem__(self, idx):
        """
        Fetch one sample, apply image preprocessing, and convert label(s) to torch.Tensor.

        Returns:
            img:   preprocessed image tensor (e.g., CxHxW)
            label: torch.Tensor or dict of torch.Tensor
        """
        # --- 0) Retrieve raw sample from base dataset
        img, label = self.base_dataset[idx]

        # --- 1) Ensure image is a PIL.Image
        if not isinstance(img, Image.Image):
            # Convert torch.Tensor to numpy
            if isinstance(img, torch.Tensor):
                img = img.cpu().numpy()
            # Now img is a numpy array; convert to PIL image
            img = self._to_pil_image(img)

        # --- 2) Apply the chosen image preprocessing pipeline
        # Expects a raw PIL image from HDF5Dataset. If the base dataset already ran
        # the HF processor, _to_pil_image above turns normalized floats into junk.
        if self.for_vision and self.processor:
            # Use HF processor (returns a batch, so take [0])
            processed = self.processor(images=img, return_tensors="pt")
            img = processed['pixel_values'][0]
        elif self.transform:
            # Distinguish between torchvision.Compose vs. Albumentations
            if isinstance(self.transform, torchvision.transforms.Compose):
                img = self.transform(img)
            else:
                # Albumentations-style: expects dict input, returns dict with 'image'
                img = self.transform(image=np.array(img))['image']

        # --- 3) Convert label(s) to torch.Tensor
        if isinstance(label, dict):
            # Multi-head labels come as dicts
            if len(label) == 1:
                # If only one head, unwrap the single value for simplicity
                only_val = next(iter(label.values()))
                label = torch.tensor(only_val, dtype=torch.long)
            else:
                # True multi-head: convert each head separately
                label = {
                    head: torch.tensor(val, dtype=torch.long)
                    for head, val in label.items()
                }
        else:
            # Scalar or array label ? single tensor
            if not isinstance(label, torch.Tensor):
                label = torch.tensor(label, dtype=torch.long)

        return img, label