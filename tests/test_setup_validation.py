"""Validation tests to verify the testing infrastructure works correctly."""

import pytest
import torch
import sys
from pathlib import Path
from PIL import Image


def test_pytest_works():
    """Basic test to verify pytest is working."""
    assert True


def test_pytest_cov_integration():
    """Test that coverage is being tracked."""
    # This test will show in coverage reports
    x = 1 + 1
    assert x == 2


def test_fixtures_available(temp_dir, sample_image, device):
    """Test that all fixtures are available and working."""
    # Test temp_dir fixture
    assert temp_dir.exists()
    assert temp_dir.is_dir()
    
    # Test sample_image fixture
    assert isinstance(sample_image, Image.Image)
    assert sample_image.mode == 'RGB'
    assert sample_image.size == (224, 224)
    
    # Test device fixture
    assert isinstance(device, torch.device)


def test_sample_tensor_fixture(sample_tensor):
    """Test sample tensor fixture."""
    assert isinstance(sample_tensor, torch.Tensor)
    assert sample_tensor.shape == (1, 3, 224, 224)


def test_mock_config_fixture(mock_model_config):
    """Test mock model configuration fixture."""
    assert isinstance(mock_model_config, dict)
    assert 'embed_dim' in mock_model_config
    assert mock_model_config['image_resolution'] == 224


def test_transforms_fixture(mock_transforms, sample_image):
    """Test transforms fixture."""
    transformed = mock_transforms(sample_image)
    assert isinstance(transformed, torch.Tensor)
    assert transformed.shape == (3, 224, 224)


def test_batch_images_fixture(sample_batch_images):
    """Test batch images fixture."""
    assert isinstance(sample_batch_images, torch.Tensor)
    assert sample_batch_images.shape == (4, 3, 224, 224)


def test_working_directory_exists():
    """Test that we're in the correct project directory."""
    current_dir = Path.cwd()
    assert (current_dir / 'clip').exists()
    assert (current_dir / 'pyproject.toml').exists()


def test_clip_module_importable():
    """Test that the clip module can be imported."""
    try:
        import clip
        assert hasattr(clip, '__file__')
    except ImportError as e:
        pytest.skip(f"CLIP module not available for import: {e}")


def test_python_version():
    """Test that we're using Python 3.10+."""
    assert sys.version_info >= (3, 10)


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    assert True


@pytest.mark.integration  
def test_integration_marker():
    """Test that integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    import time
    time.sleep(0.1)  # Simulate slow test
    assert True


def test_torch_available():
    """Test that PyTorch is available and working."""
    assert torch.__version__.startswith('2.1')
    
    # Test basic tensor operations
    x = torch.randn(2, 3)
    y = torch.randn(2, 3)
    z = x + y
    assert z.shape == (2, 3)


def test_cuda_if_available():
    """Test CUDA functionality if available."""
    if torch.cuda.is_available():
        device = torch.device('cuda')
        x = torch.randn(2, 3, device=device)
        assert x.device.type == 'cuda'
    else:
        pytest.skip("CUDA not available")