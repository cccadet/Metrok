import torch
import torch.nn.functional as F

from metrok.data.toy import make_spirals, make_xor
from metrok.models.mlp import MLP
from metrok.rules import DFA, Backprop, PhaseDissonance
from metrok.rules.phase import coupling
from metrok.seeding import init_weights_, load_shared_init, make_generator, seed_everything
from metrok.train import TrainConfig, train

CPU = torch.device("cpu")


def _model(sizes=(2, 16, 16, 3), seed=0):
    m = MLP(list(sizes))
    init_weights_(m, make_generator(seed, 0))
    return m


def _batch(n=32, d=2, c=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, d, generator=g), torch.randint(0, c, (n,), generator=g)


def _bp_grads(model, x, y):
    model.zero_grad()
    F.cross_entropy(model(x), y).backward()
    return {n: p.grad.clone() for n, p in model.named_parameters()}


def test_coupling_matches_bruteforce():
    g = torch.Generator().manual_seed(0)
    ti, tj = torch.rand(4, 5, generator=g) * 6, torch.rand(4, 7, generator=g) * 6
    w = torch.randn(5, 7, generator=g)
    brute = (w[None] * torch.sin(tj[:, None, :] - ti[:, :, None])).sum(-1)
    torch.testing.assert_close(coupling(ti, tj, w), brute, rtol=1e-5, atol=1e-5)


def test_dfa_output_layer_matches_backprop():
    m, (x, y) = _model(), _batch()
    bp = _bp_grads(m, x, y)
    rule = DFA()
    rule.setup(m, 0, CPU)
    rule.compute_grads(m, x, y)
    torch.testing.assert_close(m.layers[-1].weight.grad, bp["layers.2.weight"])
    torch.testing.assert_close(m.layers[-1].bias.grad, bp["layers.2.bias"])


def test_phase_output_layer_approaches_backprop_for_small_beta():
    m, (x, y) = _model(), _batch()
    bp = _bp_grads(m, x, y)
    rule = PhaseDissonance(variant="V3", beta=1e-3)
    rule.setup(m, 0, CPU)
    rule.compute_grads(m, x, y)
    torch.testing.assert_close(
        m.layers[-1].weight.grad, bp["layers.2.weight"], rtol=1e-3, atol=1e-5
    )


def test_phase_without_coupling_gives_no_hidden_update():
    m, (x, y) = _model(), _batch()
    for variant in ("V1", "V2", "V3"):
        rule = PhaseDissonance(variant=variant, K=0.0)
        rule.setup(m, 0, CPU)
        rule.compute_grads(m, x, y)
        assert m.layers[0].weight.grad.abs().max() == 0
        assert m.layers[-1].weight.grad.abs().max() > 0


def test_phase_hidden_signal_aligns_with_backprop_last_hidden():
    """Na última camada escondida, com β pequeno e um passo, o sinal de fase é
    Σ_k W_ki cos(θ_k − θ_i) (p − y)_k: deve ter correlação positiva com o gradiente."""
    m, (x, y) = _model((2, 32, 3)), _batch()
    bp = _bp_grads(m, x, y)
    rule = PhaseDissonance(variant="V3", beta=1e-2, T=1, K=0.1, use_derivative=True)
    rule.setup(m, 0, CPU)
    rule.compute_grads(m, x, y)
    cos = F.cosine_similarity(m.layers[0].weight.grad.flatten(), bp["layers.0.weight"].flatten(), 0)
    assert cos > 0


def test_tau_masks_updates():
    m, (x, y) = _model(), _batch()
    rule = PhaseDissonance(variant="V1", tau=10.0)  # d <= 2 sempre
    rule.setup(m, 0, CPU)
    stats = rule.compute_grads(m, x, y)
    assert all(p.grad.abs().max() == 0 for p in m.parameters())
    assert stats.extras["updated_frac/1"] == 0


def test_shared_init_is_reused(tmp_path):
    a, b = MLP([2, 8, 2]), MLP([2, 8, 2])
    path = load_shared_init(a, "t", 3, init_dir=tmp_path)
    torch.manual_seed(123)  # estado global diferente não pode mudar o init
    load_shared_init(b, "t", 3, init_dir=tmp_path)
    assert path.exists()
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def _run(rule, data, sizes, seed, tmp_path, epochs=30, bs=64, lr=0.01):
    seed_everything(seed)
    m = MLP(sizes)
    load_shared_init(m, "det", seed, init_dir=tmp_path)
    cfg = TrainConfig(epochs=epochs, batch_size=bs, lr=lr, log_every=epochs)
    return train(m, rule, data.train, data.test, cfg, seed, CPU)


def test_training_is_deterministic(tmp_path):
    data = make_spirals(n_per_class=100)
    r1 = _run(PhaseDissonance(variant="V4", sigma=0.05), data, [2, 16, 2], 0, tmp_path, epochs=3)
    r2 = _run(PhaseDissonance(variant="V4", sigma=0.05), data, [2, 16, 2], 0, tmp_path, epochs=3)

    def strip(hist):
        return [{k: v for k, v in h.items() if k != "epoch_time_s"} for h in hist]

    assert strip(r1.history) == strip(r2.history)


def test_backprop_solves_xor(tmp_path):
    res = _run(Backprop(), make_xor(), [2, 8, 2], 0, tmp_path, epochs=300, bs=4, lr=0.05)
    assert res.final["test_acc"] == 1.0


def test_percentile_tau_updates_requested_fraction():
    m, (x, y) = _model((2, 64, 3)), _batch(n=128)
    rule = PhaseDissonance(variant="V1", tau_mode="percentile", tau_pct=80.0)
    rule.setup(m, 0, CPU)
    stats = rule.compute_grads(m, x, y)
    frac = stats.extras["updated_frac/1"].item()
    assert 0.15 < frac < 0.25
    assert m.layers[0].weight.grad.abs().max() > 0


def test_dissonance_is_not_flushed_to_zero_for_small_deltas():
    m, (x, y) = _model((2, 64, 3)), _batch(n=128)
    # Nos padrões (K=0.05, β=0.1) Δθ escondido fica ~1e-3. Bem abaixo disso, Δθ some na
    # própria subtração θ_emp − θ_livre em fp32 (limitação conhecida).
    rule = PhaseDissonance(variant="V1", tau=0.0)
    rule.setup(m, 0, CPU)
    stats = rule.compute_grads(m, x, y)
    assert stats.extras["updated_frac/1"].item() > 0.99


def test_h1_ablation_backprops_phase_signal_below():
    """H1 numa rede com 2 escondidas: a camada 2 recebe o sinal de fase s₂ e a camada 1
    recebe δ₁ = (s₂ W₂) ⊙ f'(z₁), a regra da cadeia a partir de s₂."""
    m, (x, y) = _model((2, 16, 16, 3)), _batch()
    rule = PhaseDissonance(variant="V3", phase_layers=1)
    rule.setup(m, 0, CPU)
    stats = rule.compute_grads(m, x, y)
    assert "dissonance/1" not in stats.extras and "dissonance/2" in stats.extras
    with torch.no_grad():
        cache = m.forward_cache(x)
        signals, _ = rule._phase_signals(m, cache, y)
        delta1 = (signals[2] @ m.layers[1].weight) * m.derivative(1, cache)
        expected_w1 = delta1.T @ x / len(x)
        expected_w2 = signals[2].T @ cache.acts[1] / len(x)
    torch.testing.assert_close(m.layers[0].weight.grad, expected_w1)
    torch.testing.assert_close(m.layers[1].weight.grad, expected_w2)


def test_total_reaches_first_layer_and_fp64_matches_fp32():
    m, (x, y) = _model((2, 16, 16, 3)), _batch()
    grads = {}
    for dt in (torch.float32, torch.float64):
        rule = PhaseDissonance(variant="V3", phase_dtype=dt)
        rule.setup(m, 0, CPU)
        rule.compute_grads(m, x, y)
        grads[dt] = m.layers[0].weight.grad.clone()
        assert m.layers[0].weight.grad.dtype == torch.float32
    assert grads[torch.float64].abs().max() > 0
    cos = F.cosine_similarity(grads[torch.float32].flatten(), grads[torch.float64].flatten(), 0)
    assert cos > 0.99


def test_mobility_recovers_chain_rule_in_linear_regime():
    """span pequeno + mobility + só acoplamento de cima: a dinâmica de fase vira a regra da
    cadeia linearizada, e o pseudo-gradiente de todas as camadas se alinha ao do backprop."""
    m, (x, y) = _model((2, 32, 32, 3)), _batch(n=128)
    bp = _bp_grads(m, x, y)
    rule = PhaseDissonance(variant="V3", span=0.1, T=8, K=0.2, mobility=True, down_coupling=False)
    rule.setup(m, 0, CPU)
    rule.compute_grads(m, x, y)
    for i in range(3):
        g = m.layers[i].weight.grad.flatten()
        assert F.cosine_similarity(g, bp[f"layers.{i}.weight"].flatten(), 0) > 0.9
