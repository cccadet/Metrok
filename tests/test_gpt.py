import copy

import pytest
import torch
import torch.nn.functional as F

from metrok.models.gpt import GPT, GPTConfig, init_gpt_
from metrok.rules.linear_blocks import LinearBlockFeedback, blocks_back, linear_blocks

CFG = GPTConfig(vocab_size=11, block_size=8, n_layer=2, n_head=2, n_embd=16)


def _model(dropout: float):
    cfg = GPTConfig(**{**CFG.__dict__, "dropout": dropout})
    m = GPT(cfg).double()
    init_gpt_(m, torch.Generator().manual_seed(0))
    m.train()
    return m


def _data():
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, CFG.vocab_size, (3, CFG.block_size), generator=g)
    y = torch.randint(0, CFG.vocab_size, (3, CFG.block_size), generator=g)
    return x, y


@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_manual_exact_backward_matches_autograd(dropout):
    m_auto = _model(dropout)
    m_man = copy.deepcopy(m_auto)
    x, y = _data()
    m_auto.drop_gen = torch.Generator().manual_seed(5)
    m_man.drop_gen = torch.Generator().manual_seed(5)  # mesmas máscaras nos dois caminhos
    logits = m_auto(x)
    F.cross_entropy(logits.reshape(-1, CFG.vocab_size), y.reshape(-1)).backward()
    rule = LinearBlockFeedback("exact", groups=2)
    rule.setup(m_man, 0, "cpu")
    stats = rule.compute_grads(m_man, x, y)
    assert torch.allclose(stats.logits, logits.detach(), atol=1e-10)
    for (name, pa), (_, pm) in zip(m_auto.named_parameters(), m_man.named_parameters()):
        assert pm.grad is not None, name
        assert torch.allclose(pa.grad, pm.grad, atol=1e-10, rtol=1e-7), name


def test_blocks_back_equals_block_masked_full_transpose():
    S, G, o, i = 3, 2, 4, 5
    w = torch.randn(S * G * o, G * i, dtype=torch.float64)
    mask = torch.zeros_like(w).view(S, G, o, G, i)
    for g in range(G):
        mask[:, g, :, g, :] = 1
    dy = torch.randn(7, S * G * o, dtype=torch.float64)
    full = dy @ (w * mask.view_as(w))
    assert torch.allclose(blocks_back(dy, linear_blocks(w, S, G)), full, atol=1e-12)


def test_sync_learns_the_diagonal_blocks_of_w():
    m = _model(0.0)
    rule = LinearBlockFeedback("satellites", groups=2, lam=0.1, sync_tokens=2048)
    rule.setup(m, 0, "cpu")
    for _ in range(60):
        rule.sync(m)
    cos = rule.alignment(m)
    assert min(cos.values()) > 0.95
    for name, lin, S in m.blocked_linears():
        ratio = rule.B[name].norm() / linear_blocks(lin.weight, S, 2).norm()
        assert 0.85 < ratio < 1.15, (name, ratio)


def test_shuffled_blocks_back_equals_permuted_block_mask():
    m = _model(0.0)
    rule = LinearBlockFeedback("blocks-exact", groups=2, shuffle=True)
    rule.setup(m, 0, "cpu")
    for name, lin, S in m.blocked_linears():
        p_out, p_in = rule.perm[name]
        out, inp = lin.weight.shape
        o, i = out // (S * 2), inp // 2
        # máscara nas coordenadas originais: (saída p_out[s,g,·], entrada p_in[g,·]) ligadas
        mask = torch.zeros_like(lin.weight)
        po = p_out.view(S, 2, o)
        pi = p_in.view(2, i)
        for s in range(S):
            for g in range(2):
                mask[po[s, g][:, None], pi[g][None, :]] = 1
        assert mask.sum() == S * 2 * o * i
        dy = torch.randn(5, out, dtype=torch.float64)
        full = dy @ (lin.weight * mask)
        assert torch.allclose(rule.linear_back(name, lin, dy), full, atol=1e-12), name
