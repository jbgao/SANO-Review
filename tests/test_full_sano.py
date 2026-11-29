import torch
import pytest
from sano.models import build_model
from sano.full_sano import AdaptiveIntegralLayer

@pytest.mark.parametrize('dim,periodic', [(1, True), (1, False), (2, True), (2, False)])
def test_full_model_forward_backward(dim, periodic):
    torch.manual_seed(11)
    x = torch.rand((2, 1, 24) if dim == 1 else (2, 1, 17, 19))
    m = build_model('sano_full', dim=dim, width=8, modes=4, layers=2,
                    rank=5, periodic=periodic)
    y = m(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.square().mean().backward()
    assert m.blocks[0].input_modes[0].weight.grad is not None
    assert m.blocks[0].output_mixing.grad is not None
    assert m.blocks[0].structure_encoder[-1].weight.grad is not None
    if not periodic:
        if dim == 1:
            assert torch.allclose(y[..., 0], torch.zeros_like(y[..., 0]))
            assert torch.allclose(y[..., -1], torch.zeros_like(y[..., -1]))
        else:
            assert torch.allclose(y[..., 0, :], torch.zeros_like(y[..., 0, :]))
            assert torch.allclose(y[..., -1, :], torch.zeros_like(y[..., -1, :]))

@pytest.mark.parametrize('dim', [1, 2])
def test_warp_is_small_and_boundary_fixed(dim):
    a = torch.rand((2, 1, 33) if dim == 1 else (2, 1, 17, 17))
    block = AdaptiveIntegralLayer(dim, 8, rank=4, modes=4)
    from sano.models import coords
    w = block.warped_coords(a)
    g = coords(a)
    assert (w - g).abs().max().item() <= 0.04 + 1e-6
    assert w.min().item() >= -1e-6 and w.max().item() <= 1 + 1e-6


def test_no_warp_identical_to_zero_warp():
    a = torch.rand(2, 1, 17, 17)
    m1 = build_model('sano_full_no_warp', dim=2, width=8, modes=4, layers=2, rank=4)
    m2 = build_model('sano_full', dim=2, width=8, modes=4, layers=2, rank=4)
    m2.load_state_dict(m1.state_dict())
    for block in m2.blocks:
        block.warp_scale = 0.0
    assert torch.allclose(m1(a), m2(a), atol=1e-6)
