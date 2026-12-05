"""GPT pequeno (como o nanoGPT) com ida e volta manuais, sem grafo.

`model(idx)` é a ida normal do PyTorch (backprop por autograd e avaliação). `forward_cache` e
`backward_manual` fazem a mesma conta à mão em `torch.no_grad()`: LayerNorm, GELU, softmax e
dropout usam os mesmos kernels que o autograd usa, e a atenção é a conta direta (QKᵀ, máscara
causal, softmax, dropout, ×V) nos dois caminhos, para a memória ser comparável.

A volta só difere entre as regras nas camadas densas dos blocos (c_attn, attn.c_proj, mlp.c_fc,
mlp.c_proj): `linear_back(name, lin, dy) -> dx` (None = Wᵀ completo). A atenção (QKᵀ e ×V, sem
pesos), LayerNorm, GELU, embeddings e a saída (lm_head, amarrada ao wte) têm volta exata.

O dropout sorteia as máscaras de um gerador próprio (`model.drop_gen`), o mesmo nos dois caminhos.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.2


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        d = cfg.n_embd
        self.ln_1 = nn.LayerNorm(d)
        self.c_attn = nn.Linear(d, 3 * d)
        self.attn_proj = nn.Linear(d, d)
        self.ln_2 = nn.LayerNorm(d)
        self.c_fc = nn.Linear(d, 4 * d)
        self.mlp_proj = nn.Linear(4 * d, d)


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.drop_gen: torch.Generator | None = None
        mask = torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool).tril()
        self.register_buffer("causal", mask, persistent=False)

    # ------------------------------------------------------------------ peças comuns
    def _mask(self, shape, ref: torch.Tensor):
        """Máscara do dropout (True = mantém) ou None sem dropout / em avaliação."""
        p = self.cfg.dropout
        if not self.training or p == 0:
            return None
        r = torch.rand(shape, generator=self.drop_gen, device=ref.device, dtype=ref.dtype)
        return r >= p

    def _drop(self, x: torch.Tensor, m):
        return x if m is None else x * m / (1 - self.cfg.dropout)

    def blocked_linears(self):
        """Camadas densas com volta em blocos: (nome, camada, nº de fatias na saída)."""
        for i, b in enumerate(self.blocks):
            yield f"blocks.{i}.c_attn", b.c_attn, 3  # q, k, v: cada um em blocos por cabeça
            yield f"blocks.{i}.attn_proj", b.attn_proj, 1
            yield f"blocks.{i}.c_fc", b.c_fc, 1
            yield f"blocks.{i}.mlp_proj", b.mlp_proj, 1

    # ------------------------------------------------------------------ ida com autograd
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        cfg, (B, T) = self.cfg, idx.shape
        H, hd = cfg.n_head, cfg.n_embd // cfg.n_head
        x = self.wte(idx) + self.wpe.weight[:T]
        x = self._drop(x, self._mask(x.shape, x))
        for b in self.blocks:
            h = F.layer_norm(x, (cfg.n_embd,), b.ln_1.weight, b.ln_1.bias, b.ln_1.eps)
            q, k, v = b.c_attn(h).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)) * (1 / math.sqrt(hd))
            att = att.masked_fill(~self.causal[:T, :T], float("-inf")).softmax(-1)
            att = self._drop(att, self._mask(att.shape, att))
            y = (att @ v).transpose(1, 2).reshape(B, T, cfg.n_embd)
            o = b.attn_proj(y)
            x = x + self._drop(o, self._mask(o.shape, o))
            h = F.layer_norm(x, (cfg.n_embd,), b.ln_2.weight, b.ln_2.bias, b.ln_2.eps)
            m = b.mlp_proj(F.gelu(b.c_fc(h)))
            x = x + self._drop(m, self._mask(m.shape, m))
        x = F.layer_norm(x, (cfg.n_embd,), self.ln_f.weight, self.ln_f.bias, self.ln_f.eps)
        return x @ self.wte.weight.T  # lm_head amarrado ao wte

    # ------------------------------------------------------------------ ida e volta manuais
    @staticmethod
    def _ln(ln: nn.LayerNorm, x):
        out, mean, rstd = torch.ops.aten.native_layer_norm(x, ln.normalized_shape, ln.weight, ln.bias, ln.eps)  # fmt: skip
        return out, (x, mean, rstd)

    @staticmethod
    def _ln_back(ln: nn.LayerNorm, c, dy):
        x, mean, rstd = c
        dx, ln.weight.grad, ln.bias.grad = torch.ops.aten.native_layer_norm_backward(
            dy, x, ln.normalized_shape, mean, rstd, ln.weight, ln.bias, [True, True, True]
        )
        return dx

    @staticmethod
    def _lin_grads(lin: nn.Linear, x, dy):
        """ΔW = erro × entrada (local), por token."""
        x2, dy2 = x.reshape(-1, x.shape[-1]), dy.reshape(-1, dy.shape[-1])
        lin.weight.grad = dy2.T @ x2
        lin.bias.grad = dy2.sum(0)

    @staticmethod
    def _lin_back(name, lin, dy, linear_back):
        if linear_back is None:
            return dy @ lin.weight
        return linear_back(name, lin, dy)

    @torch.no_grad()
    def forward_cache(self, idx: torch.Tensor):
        cfg, (B, T) = self.cfg, idx.shape
        H, hd = cfg.n_head, cfg.n_embd // cfg.n_head
        c = {"idx": idx, "blocks": []}
        x = self.wte(idx) + self.wpe.weight[:T]
        c["m_emb"] = self._mask(x.shape, x)
        x = self._drop(x, c["m_emb"])
        for b in self.blocks:
            d = {}
            h, d["ln1"] = self._ln(b.ln_1, x)
            d["h1"] = h
            qkv = F.linear(h, b.c_attn.weight, b.c_attn.bias)
            d["qkv"] = qkv
            q, k, v = qkv.view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
            att = (q @ k.transpose(-1, -2)).mul_(1 / math.sqrt(hd))
            att = att.masked_fill_(~self.causal[:T, :T], float("-inf")).softmax(-1)
            d["P"] = att
            d["m_att"] = self._mask(att.shape, att)
            y = (self._drop(att, d["m_att"]) @ v).transpose(1, 2).reshape(B, T, cfg.n_embd)
            d["y"] = y
            o = F.linear(y, b.attn_proj.weight, b.attn_proj.bias)
            d["m_o"] = self._mask(o.shape, o)
            x = x + self._drop(o, d["m_o"])
            h, d["ln2"] = self._ln(b.ln_2, x)
            d["h2"] = h
            u = F.linear(h, b.c_fc.weight, b.c_fc.bias)
            d["u"] = u
            g = F.gelu(u)
            d["g"] = g
            m = F.linear(g, b.mlp_proj.weight, b.mlp_proj.bias)
            d["m_m"] = self._mask(m.shape, m)
            x = x + self._drop(m, d["m_m"])
            c["blocks"].append(d)
        hf, c["lnf"] = self._ln(self.ln_f, x)
        c["hf"] = hf
        c["logits"] = hf @ self.wte.weight.T
        return c

    @torch.no_grad()
    def backward_manual(self, c, d_logits: torch.Tensor, linear_back=None) -> None:
        """Escreve .grad em todos os parâmetros; consome o cache. `d_logits` = ∂perda/∂logits."""
        cfg = self.cfg
        B, T = c["idx"].shape
        H, hd, D = cfg.n_head, cfg.n_embd // cfg.n_head, cfg.n_embd
        hf = c.pop("hf")
        wte_grad = d_logits.reshape(-1, d_logits.shape[-1]).T @ hf.reshape(-1, D)
        del hf
        dx = self._ln_back(self.ln_f, c.pop("lnf"), d_logits @ self.wte.weight)
        for i in range(len(self.blocks) - 1, -1, -1):
            b, d = self.blocks[i], c["blocks"].pop()
            # MLP
            dm = self._drop(dx, d.pop("m_m"))
            g = d.pop("g")
            self._lin_grads(b.mlp_proj, g, dm)
            dg = self._lin_back(f"blocks.{i}.mlp_proj", b.mlp_proj, dm, linear_back)
            del g, dm
            du = torch.ops.aten.gelu_backward(dg, d.pop("u"))
            del dg
            h = d.pop("h2")
            self._lin_grads(b.c_fc, h, du)
            dh = self._lin_back(f"blocks.{i}.c_fc", b.c_fc, du, linear_back)
            del h, du
            dx = dx + self._ln_back(b.ln_2, d.pop("ln2"), dh)
            # atenção
            do = self._drop(dx, d.pop("m_o"))
            y = d.pop("y")
            self._lin_grads(b.attn_proj, y, do)
            dy = self._lin_back(f"blocks.{i}.attn_proj", b.attn_proj, do, linear_back)
            del y, do
            dy = dy.view(B, T, H, hd).transpose(1, 2)
            q, k, v = d.pop("qkv").view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
            P, m_att = d.pop("P"), d.pop("m_att")
            Pd = self._drop(P, m_att)
            dv = Pd.transpose(-1, -2) @ dy
            dPd = dy @ v.transpose(-1, -2)
            del Pd, dy
            dP = self._drop(dPd, m_att)
            del dPd
            datt = torch.ops.aten._softmax_backward_data(dP, P, -1, P.dtype).mul_(1 / math.sqrt(hd))
            del dP, P
            dq, dk = datt @ k, datt.transpose(-1, -2) @ q
            del datt
            dqkv = torch.stack([dq, dk, dv]).permute(1, 3, 0, 2, 4).reshape(B, T, 3 * D)
            del dq, dk, dv
            h = d.pop("h1")
            self._lin_grads(b.c_attn, h, dqkv)
            dh = self._lin_back(f"blocks.{i}.c_attn", b.c_attn, dqkv, linear_back)
            del h, dqkv
            dx = dx + self._ln_back(b.ln_1, d.pop("ln1"), dh)
        dx = self._drop(dx, c.pop("m_emb"))
        idx = c["idx"]
        wte_grad.index_add_(0, idx.reshape(-1), dx.reshape(-1, D))
        self.wte.weight.grad = wte_grad
        wpe = torch.zeros_like(self.wpe.weight)
        wpe[:T] = dx.sum(0)
        self.wpe.weight.grad = wpe


def init_gpt_(model: GPT, generator: torch.Generator) -> None:
    """Inicialização do nanoGPT: normal(0, 0.02); projeções de volta ao resíduo com
    0.02/sqrt(2L); vieses zero; LayerNorm padrão."""
    std = 0.02
    proj_std = std / math.sqrt(2 * model.cfg.n_layer)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias") or ".ln_" in name or name.startswith("ln_f"):
                continue
            s = proj_std if name.endswith(("attn_proj.weight", "mlp_proj.weight")) else std
            nn.init.normal_(p, 0.0, s, generator=generator)
