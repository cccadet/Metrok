import copy

import torch
import torch.nn.functional as F

from metrok.models.resnet import ResNet18
from metrok.rules.blocks import diag_blocks, grouped_input
from metrok.rules.satellites import BlockFeedback

WIDTHS = (16, 16, 32, 32)  # pequena, divisível por 8 grupos


def _model():
    torch.manual_seed(0)
    return ResNet18(widths=WIDTHS).double()


def _batch(n=6):
    g = torch.Generator().manual_seed(1)
    return torch.randn(n, 3, 16, 16, generator=g, dtype=torch.float64), torch.tensor(
        [0, 1, 2, 3, 4, 5][:n]
    )


def test_manual_exact_backward_matches_autograd():
    m_auto, x_y = _model(), _batch()
    m_man = copy.deepcopy(m_auto)
    x, y = x_y
    m_auto.train()
    F.cross_entropy(m_auto(x), y).backward()
    rule = BlockFeedback("exact")
    rule.setup(m_man, 0, "cpu")
    stats = rule.compute_grads(m_man, x, y)
    assert torch.allclose(stats.loss, F.cross_entropy(m_auto(x), y).detach(), atol=1e-6)
    for (name, pa), (_, pm) in zip(m_auto.named_parameters(), m_man.named_parameters()):
        assert pm.grad is not None, name
        assert torch.allclose(pa.grad, pm.grad, atol=1e-9, rtol=1e-6), name
    # as médias móveis do BatchNorm andam igual (o autograd rodou a ida 2 vezes)
    m_man2 = copy.deepcopy(_model())
    m_auto2 = copy.deepcopy(m_man2)
    m_auto2.train()
    m_auto2(x)
    rule.compute_grads(m_man2, x, y)
    for (name, ba), (_, bm) in zip(m_auto2.named_buffers(), m_man2.named_buffers()):
        assert torch.allclose(ba.double(), bm.double(), atol=1e-9), name


def test_grouped_input_equals_block_masked_full_transpose():
    conv = torch.nn.Conv2d(16, 32, 3, 2, 1, bias=False).double()
    G = 8
    dz = torch.randn(2, 32, 4, 4, dtype=torch.float64)
    shape = torch.Size((2, 16, 8, 8))
    mask = torch.zeros(32, 16, 1, 1, dtype=torch.float64)
    for i in range(G):
        mask[i * 4 : (i + 1) * 4, i * 2 : (i + 1) * 2] = 1
    full = torch.nn.grad.conv2d_input(shape, conv.weight * mask, dz, conv.stride, conv.padding)
    got = grouped_input(shape, diag_blocks(conv.weight, G), dz, conv, G)
    assert torch.allclose(full, got, atol=1e-12)


def test_sync_learns_the_diagonal_blocks_of_w():
    model = _model()
    rule = BlockFeedback("satellites", groups=8, lam=0.05, sigma=0.05)
    rule.setup(model, 0, "cpu")
    # amostras suficientes na camada mais funda (4×4 posições × 32 imagens)
    x = torch.randn(32, 3, 32, 32, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    cache = model.forward_cache(x)
    before = rule.alignment(model)
    for _ in range(100):
        rule.sync(model, cache)
    after = rule.alignment(model)
    assert min(after.values()) > 0.9
    assert min(after.values()) > max(before.values())
    # e na escala certa (média de ⟨Δz ⊗ ξ⟩/σ² = W, não W × nº de posições)
    for name, conv in model.named_convs():
        ratio = rule.B[name].norm() / diag_blocks(conv.weight, 8).norm()
        assert 0.8 < ratio < 1.25, (name, ratio)
