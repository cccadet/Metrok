import torch
import torch.nn.functional as F

from metrok.models.conv import SmallCNN
from metrok.rules import DFA, PhaseDissonance
from metrok.seeding import init_weights_, make_generator

CPU = torch.device("cpu")


def _cnn():
    m = SmallCNN(channels=(4, 6, 8), in_shape=(3, 8, 8))
    init_weights_(m, make_generator(0, 0))
    return m


def _batch(n=16):
    g = torch.Generator().manual_seed(0)
    return torch.randn(n, 3, 8, 8, generator=g), torch.randint(0, 10, (n,), generator=g)


def test_hidden_shapes():
    assert _cnn().hidden_shapes() == [(4, 8, 8), (6, 4, 4), (8, 2, 2)]


def test_transpose_is_vjp_of_forward():
    m, (x, _) = _cnn(), _batch()
    acts = m.forward_cache(x).acts
    for i in range(len(m.layers)):
        a = acts[i].detach().requires_grad_(True)
        z = m.forward_nobias(i, a)
        g = torch.randn_like(z)
        (expected,) = torch.autograd.grad(z, a, g)
        torch.testing.assert_close(m.transpose(i, g, a.shape), expected, rtol=1e-4, atol=1e-5)


def test_param_grads_match_autograd():
    m, (x, _) = _cnn(), _batch()
    acts = m.forward_cache(x).acts
    for i in range(len(m.layers)):
        a = acts[i].detach()
        m.zero_grad()
        z = m.apply_layer(i, a)
        s = torch.randn_like(z)
        z.backward(s / len(x))
        expected = (m.layers[i].weight.grad.clone(), m.layers[i].bias.grad.clone())
        m.set_param_grads(i, a, s)
        torch.testing.assert_close(m.layers[i].weight.grad, expected[0], rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(m.layers[i].bias.grad, expected[1], rtol=1e-4, atol=1e-6)


def _bp(m, x, y):
    m.zero_grad()
    F.cross_entropy(m(x), y).backward()
    return {n: p.grad.clone() for n, p in m.named_parameters()}


def test_dfa_runs_on_cnn_and_output_matches_backprop():
    m, (x, y) = _cnn(), _batch()
    bp = _bp(m, x, y)
    rule = DFA()
    rule.setup(m, 0, CPU)
    rule.compute_grads(m, x, y)
    torch.testing.assert_close(m.layers[-1].weight.grad, bp["layers.3.weight"])
    assert all(m.layers[i].weight.grad.abs().max() > 0 for i in range(4))


def test_phase_on_cnn_recovers_chain_rule_in_linear_regime():
    m, (x, y) = _cnn(), _batch(64)
    bp = _bp(m, x, y)
    rule = PhaseDissonance(variant="V3", span=0.1, T=8, K=0.2, mobility=True, down_coupling=False)
    rule.setup(m, 0, CPU)
    rule.compute_grads(m, x, y)
    for i in range(4):
        cos = F.cosine_similarity(
            m.layers[i].weight.grad.flatten(), bp[f"layers.{i}.weight"].flatten(), 0
        )
        assert cos > 0.9, (i, cos)


def test_phase_v2_and_ablation_run_on_cnn():
    m, (x, y) = _cnn(), _batch()
    for rule in (
        PhaseDissonance("V2", span=0.1, mobility=True),
        PhaseDissonance("V1", span=0.1, mobility=True, phase_layers=1),
    ):
        rule.setup(m, 0, CPU)
        rule.compute_grads(m, x, y)
        assert all(m.layers[i].weight.grad is not None for i in range(4))
