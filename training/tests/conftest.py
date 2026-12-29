import os
import sys

import pytest
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture
def random_vgg19(monkeypatch):
    """VGG19 without downloading the ImageNet weights (the tap logic does not depend on them)."""
    real = models.vgg19
    monkeypatch.setattr(models, 'vgg19', lambda weights=None: real(weights=None))
