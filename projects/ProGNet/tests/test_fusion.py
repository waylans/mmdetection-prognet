import pytest


torch = pytest.importorskip("torch")

from projects.ProGNet.prognet.models.fusion import CrossModalDetectionNeck


def test_fusion_shape_and_gradients():
    module = CrossModalDetectionNeck(
        in_channels=32,
        out_channels=32,
        num_heads=4,
        max_source_tokens=64,
    )
    visible = torch.randn(2, 32, 12, 16, requires_grad=True)
    thermal = torch.randn(2, 32, 12, 16, requires_grad=True)
    output = module(visible, thermal)
    assert output.shape == visible.shape
    output.mean().backward()
    assert visible.grad is not None
    assert thermal.grad is not None

