import torch

from metrok.data.cifar import CropFlip


def _crop_flip(seed: int, x: torch.Tensor) -> torch.Tensor:
    g = torch.Generator()
    g.manual_seed(seed)
    return CropFlip(g)(x)


def test_shape_dtype_and_determinism():
    x = torch.randint(0, 256, (16, 3, 32, 32), dtype=torch.uint8)
    a, b = _crop_flip(0, x), _crop_flip(0, x)
    assert a.shape == x.shape and a.dtype == torch.uint8
    assert torch.equal(a, b)
    assert not torch.equal(a, _crop_flip(1, x))


def test_each_output_is_a_shifted_or_flipped_crop():
    x = torch.randint(1, 256, (8, 3, 32, 32), dtype=torch.uint8)  # sem zeros: zero = borda
    out = _crop_flip(3, x)
    xp = torch.nn.functional.pad(x, (4, 4, 4, 4))
    for i in range(len(x)):
        found = any(
            torch.equal(out[i], c) or torch.equal(out[i], c.flip(2))
            for c in (xp[i, :, oy : oy + 32, ox : ox + 32] for oy in range(9) for ox in range(9))
        )
        assert found
