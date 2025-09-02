"""Shared pytest fixtures for QualiCLIP testing."""

import os
import tempfile
import shutil
from pathlib import Path
from typing import Generator, Dict, Any
import pytest
import torch
from PIL import Image
import numpy as np


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for testing."""
    temp_path = Path(tempfile.mkdtemp())
    try:
        yield temp_path
    finally:
        shutil.rmtree(temp_path)


@pytest.fixture
def sample_image() -> Image.Image:
    """Create a sample RGB image for testing."""
    # Create a simple 224x224 RGB image with random colors
    np.random.seed(42)  # For reproducible tests
    image_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    return Image.fromarray(image_array, mode='RGB')


@pytest.fixture
def sample_image_path(temp_dir: Path, sample_image: Image.Image) -> Path:
    """Save sample image to temporary file and return path."""
    image_path = temp_dir / "sample_image.png"
    sample_image.save(image_path)
    return image_path


@pytest.fixture
def sample_tensor() -> torch.Tensor:
    """Create a sample normalized tensor for testing."""
    torch.manual_seed(42)  # For reproducible tests
    return torch.randn(1, 3, 224, 224)


@pytest.fixture
def device() -> torch.device:
    """Get the appropriate device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def mock_model_config() -> Dict[str, Any]:
    """Mock model configuration for testing."""
    return {
        "embed_dim": 512,
        "image_resolution": 224,
        "vision_layers": 12,
        "vision_width": 768,
        "vision_patch_size": 32,
        "context_length": 77,
        "vocab_size": 49408,
        "transformer_width": 512,
        "transformer_heads": 8,
        "transformer_layers": 12
    }


@pytest.fixture
def mock_transforms():
    """Mock image transforms for testing."""
    import torchvision.transforms as transforms
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073], 
            std=[0.26862954, 0.26130258, 0.27577711]
        ),
    ])


@pytest.fixture
def sample_batch_images(sample_tensor: torch.Tensor) -> torch.Tensor:
    """Create a batch of sample images for testing."""
    return sample_tensor.repeat(4, 1, 1, 1)  # Batch size of 4


@pytest.fixture
def mock_tokenizer_vocab(temp_dir: Path) -> Path:
    """Create a mock BPE vocabulary file for testing."""
    vocab_path = temp_dir / "test_vocab.txt.gz"
    # Create a minimal vocab file for testing
    import gzip
    with gzip.open(vocab_path, 'wt', encoding='utf-8') as f:
        f.write("hello world\n")
        f.write("test token\n")
    return vocab_path


@pytest.fixture(autouse=True)
def cleanup_cuda():
    """Clean up CUDA memory after each test if available."""
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@pytest.fixture
def set_random_seeds():
    """Set random seeds for reproducible testing."""
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)


@pytest.fixture
def original_working_dir():
    """Store and restore original working directory."""
    original_dir = os.getcwd()
    yield original_dir
    os.chdir(original_dir)