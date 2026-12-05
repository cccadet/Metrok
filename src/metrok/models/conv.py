from torch import nn

from metrok.models.mlp import LayerNet


class SmallCNN(LayerNet):
    """Três convoluções 3×3 e uma densa (etapa 2). Sem pooling: a redução espacial vem do
    stride 2, para que toda camada seja uma operação linear com transposta simples.

    32×32×3 → conv 32 (s1) → conv 64 (s2, 16×16) → conv 128 (s2, 8×8) → densa 10.
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (32, 64, 128),
        strides: tuple[int, ...] = (1, 2, 2),
        in_shape: tuple[int, int, int] = (3, 32, 32),
        n_classes: int = 10,
        activation: str = "tanh",
    ):
        c_in, h, w = in_shape
        layers: list[nn.Module] = []
        for c, s in zip(channels, strides, strict=True):
            layers.append(nn.Conv2d(c_in, c, 3, stride=s, padding=1))
            c_in, h, w = c, (h - 1) // s + 1, (w - 1) // s + 1
        layers.append(nn.Linear(c_in * h * w, n_classes))
        super().__init__(layers, activation)
        self.input_shape = in_shape
        self.channels = channels
