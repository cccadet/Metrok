import torch

import metrok


def test_import():
    assert metrok.__doc__


def test_torch_runs():
    x = torch.ones(2, 2)
    assert (x @ x).sum().item() == 8.0
