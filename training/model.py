"""The W8 L1, W12 shared-state and W13 head B path through the looped RWKV-7 model.

Each pass owns its layer norms, time-shift vectors and gain parameters. The quantized
block and vocabulary table are shared. See README.md for attribution and scope.
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from wkv import wkv7, wkv7_reference


@dataclass
class Config:
    vocab: int = 4096
    d: int = 320
    head: int = 16
    ffn_mult: float = 4.0
    loops: int = 8
    emb_rank: int = 128
    act_bits: int = 8
    weight_bits: int = 4
    shared_state: bool = False
    state_bits_mat: int = 0
    state_bits_vec: int = 0
    state_clip: float = 0.0
    scale16: bool = False
    vfirst_bits: int = 0
    out_proj: bool = False

    @classmethod
    def w12(cls):
        return cls(shared_state=True, state_bits_mat=8, state_bits_vec=8, state_clip=256.0)

    @classmethod
    def w13(cls):
        return replace(cls.w12(), scale16=True, vfirst_bits=8, out_proj=True)


def f16(s: torch.Tensor, on: bool) -> torch.Tensor:
    """Round a stored scale to fp16 (deploy-exact ledger) when on."""
    return s.half().float().to(s.dtype) if on else s


def int_weight(w: torch.Tensor, bits: int, s16: bool = False) -> torch.Tensor:
    """Signed int-N weights, one absmax scale per output row, STE."""
    qmax = 2 ** (bits - 1) - 1
    s = f16(w.abs().amax(-1, keepdim=True).clamp(min=1e-8) / qmax, s16)
    q = (w / s.masked_fill(s == 0, 1)).round().clamp(-qmax - 1, qmax) * s
    return w + (q - w).detach()


def quant_act(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-token absmax symmetric fake quantization, STE."""
    if bits <= 0:
        return x
    qmax = 2 ** (bits - 1) - 1
    s = x.detach().abs().amax(-1, keepdim=True).clamp(min=1e-5) / qmax
    q = (x / s).round().clamp(-qmax - 1, qmax) * s
    return x + (q - x).detach()


def quant_state(x: torch.Tensor, bits: int, dims, s16: bool = False) -> torch.Tensor:
    """Symmetric absmax fake quantization of a stored state tensor over `dims` (one scale per remaining
    index, i.e. per batch row and head for the WKV matrix), STE. Models the SRAM write-back."""
    if bits <= 0:
        return x
    qmax = 2 ** (bits - 1) - 1
    s = f16(x.detach().abs().amax(dims, keepdim=True).clamp(min=1e-8) / qmax, s16)
    q = (x / s.masked_fill(s == 0, 1)).round().clamp(-qmax - 1, qmax) * s
    return x + (q - x).detach()


class QLinear(nn.Module):
    """INT4 row weights and activation fake quantization with straight-through gradients."""

    def __init__(self, din, dout, config):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dout, din))
        self.config = config
        self._wq = None

    def qweight(self):
        if self._wq is not None:
            return self._wq
        return int_weight(self.weight, self.config.weight_bits, self.config.scale16)

    def forward(self, x, gain=None):
        x = quant_act(x, self.config.act_bits)
        y = F.linear(x, self.qweight().to(x.dtype))
        return y if gain is None else y * (1 + gain.to(y.dtype))


def ortho_(w: torch.Tensor, scale: float):
    """Orthogonal initialization with the RWKV-7 gain."""
    rows, cols = w.shape
    gain = math.sqrt(rows / cols) if rows > cols else 1.0
    nn.init.orthogonal_(w, gain=gain * scale)
    return w


def lora_dims(C: int):
    r32 = lambda x: max(32, int(round(x / 32) * 32))
    return dict(w=r32(2.5 * C ** 0.5), a=r32(2.5 * C ** 0.5), v=r32(1.7 * C ** 0.5), g=r32(5 * C ** 0.5))


class Vectors(nn.Module):
    """All per-channel parameters of one RWKV-7 block, initialised as in the reference
    (RWKV-7 x070) for depth `layer_id` of `n_layer`."""

    def __init__(self, C: int, H: int, layer_id: int, n_layer: int):
        super().__init__()
        N = C // H
        r01 = layer_id / max(1, n_layer - 1)
        r10 = 1.0 - layer_id / n_layer
        ddd = torch.arange(C, dtype=torch.float32) / C
        n = torch.arange(C, dtype=torch.float32)
        linear = n / (C - 1) - 0.5
        zigzag = ((n % N) - (N - 1) / 2) / ((N - 1) / 2)
        zigzag = zigzag * zigzag.abs()
        www = -6 + 6 * (n / (C - 1)) ** (1 + 1 * r01 ** 0.3)
        p = lambda t: nn.Parameter(t.float().reshape(C).clone())
        self.ln1_w, self.ln1_b = p(torch.ones(C)), p(torch.zeros(C))
        self.ln2_w, self.ln2_b = p(torch.ones(C)), p(torch.zeros(C))
        self.x_r = p(1.0 - ddd ** (0.2 * r10))
        self.x_w = p(1.0 - ddd ** (0.9 * r10))
        self.x_k = p(1.0 - ddd ** (0.7 * r10))
        self.x_v = p(1.0 - ddd ** (0.7 * r10))
        self.x_a = p(1.0 - ddd ** (0.9 * r10))
        self.x_g = p(1.0 - ddd ** (0.2 * r10))
        self.w0 = p(www + 0.5 + zigzag * 2.5)
        self.a0 = p(torch.zeros(C) - 0.19 + zigzag * 0.3 + linear * 0.4)
        self.v0 = p(torch.zeros(C) + 0.73 - linear * 0.4)
        self.k_k = p(torch.zeros(C) + 0.71 - linear * 0.1)
        self.k_a = p(torch.zeros(C) + 1.02)
        self.r_k = p(torch.zeros(C) - 0.04)           # reference shape (H, N), stored flat
        self.lnx_w = p(torch.full((C,), ((1 + layer_id) / n_layer) ** 0.7))
        self.lnx_b = p(torch.zeros(C))
        self.fx_k = p(1.0 - ddd ** (r10 ** 4))


class Gains(nn.Module):
    """Per-pass output gains (y * (1 + g)) for the six big projections."""

    def __init__(self, C: int, F_: int):
        super().__init__()
        self.r, self.k, self.v, self.o = (nn.Parameter(torch.zeros(C)) for _ in range(4))
        self.fk, self.fv = nn.Parameter(torch.zeros(F_)), nn.Parameter(torch.zeros(C))


class Block(nn.Module):
    """Matrices of one RWKV-7 block (time mix + channel mix). Vectors live outside so they
    can be shared (looped) or per pass."""

    def __init__(self, c: Config, layer_id: int, n_layer: int):
        super().__init__()
        C, N = c.d, c.head
        self.C, self.H, self.N = C, C // N, N
        self.F = int(c.ffn_mult * C)
        self.vfirst_bits, self.s16 = c.vfirst_bits, c.scale16
        self.receptance = QLinear(C, C, c)
        self.key = QLinear(C, C, c)
        self.value = QLinear(C, C, c)
        self.output = QLinear(C, C, c)
        self.ffn_key = QLinear(C, self.F, c)
        self.ffn_value = QLinear(self.F, C, c)
        ld = lora_dims(C)
        self.w1, self.w2 = QLinear(C, ld["w"], c), QLinear(ld["w"], C, c)
        self.a1, self.a2 = QLinear(C, ld["a"], c), QLinear(ld["a"], C, c)
        self.v1, self.v2 = QLinear(C, ld["v"], c), QLinear(ld["v"], C, c)
        self.g1, self.g2 = QLinear(C, ld["g"], c), QLinear(ld["g"], C, c)
        with torch.no_grad():
            s = C ** -0.5
            self.receptance.weight.uniform_(-0.5 * s, 0.5 * s)
            self.key.weight.uniform_(-0.05 * s, 0.05 * s)
            self.value.weight.uniform_(-0.5 * s, 0.5 * s)
            self.output.weight.zero_()
            self.ffn_key.weight.uniform_(-0.5 * s, 0.5 * s)
            self.ffn_value.weight.zero_()
            # reference: w1/a1/v1/g1 = 0 (stored here transposed as (out, in)), w2.. = ortho(0.1)
            for m in (self.w1, self.a1, self.v1, self.g1):
                m.weight.zero_()
            for m in (self.w2, self.a2, self.v2, self.g2):
                ref = ortho_(torch.empty(m.weight.shape[1], m.weight.shape[0]), 0.1)  # reference shape (r, C)
                m.weight.copy_(ref.T)

    @staticmethod
    def shift(x, st, key):
        """x[t-1] - x[t]; with a recurrent state dict the previous token comes from st[key]."""
        if st is None:
            return F.pad(x, (0, 0, 1, -1)) - x
        prev = torch.cat([st[key][:, None].to(x.dtype), x[:, :-1]], 1)
        st[key] = x[:, -1] if st.get("_grad") else x[:, -1].detach()
        return prev - x

    def tmix(self, x, vec: Vectors, v_first, first: bool, gains, st=None):
        B, T, C = x.shape
        H, N = self.H, self.N
        xx = self.shift(x, st, "att_x")           # time shift: x[t-1] - x[t]
        xr, xw, xk = x + xx * vec.x_r, x + xx * vec.x_w, x + xx * vec.x_k
        xv, xa, xg = x + xx * vec.x_v, x + xx * vec.x_a, x + xx * vec.x_g
        r = self.receptance(xr, gains.r)
        w = -F.softplus(-(vec.w0 + self.w2(torch.tanh(self.w1(xw))))) - 0.5
        k = self.key(xk, gains.k)
        v = self.value(xv, gains.v)
        if first:
            v_first = quant_state(v, self.vfirst_bits, (-1,), self.s16) if self.vfirst_bits else v
        else:
            v = v + (v_first - v) * torch.sigmoid(vec.v0 + self.v2(self.v1(xv)))
        a = torch.sigmoid(vec.a0 + self.a2(self.a1(xa)))
        g = self.g2(torch.sigmoid(self.g1(xg)))
        kk = F.normalize((k * vec.k_k).view(B, T, H, N), dim=-1, p=2.0).view(B, T, C)
        k = k * (1 + (a - 1) * vec.k_a)
        if st is None:
            y = wkv7(r, w, k, v, -kk, kk * a, H)
        else:  # recurrent decode: carry the WKV state (fp32 sequential reference)
            sh = lambda t: t.reshape(B, T, H, N)
            y, st["S"] = wkv7_reference(sh(r), sh(w), sh(k), sh(v), sh(-kk), sh(kk * a), state=st["S"], return_state=True)
            y = y.reshape(B, T, C)
        y = F.group_norm(y.reshape(B * T, C).float(), H, vec.lnx_w, vec.lnx_b, eps=64e-5).view(B, T, C).to(x.dtype)
        bonus = (r.view(B, T, H, N) * k.view(B, T, H, N) * vec.r_k.view(H, N)).sum(-1, keepdim=True)
        y = y + (bonus * v.view(B, T, H, N)).view(B, T, C)
        return self.output(y * g, gains.o), v_first

    def cmix(self, x, vec: Vectors, gains, st=None):
        xx = self.shift(x, st, "ffn_x")
        k = x + xx * vec.fx_k
        k = torch.relu(self.ffn_key(k, gains.fk)) ** 2
        return self.ffn_value(k, gains.fv)

    def forward(self, x, vec, v_first, first, gains, st=None):
        h, v_first = self.tmix(F.layer_norm(x, (self.C,), vec.ln1_w, vec.ln1_b),
                               vec, v_first, first, gains, st)
        x = x + h
        x = x + self.cmix(F.layer_norm(x, (self.C,), vec.ln2_w, vec.ln2_b), vec, gains, st)
        return x, v_first


class LoopedRWKV7(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        assert c.d % c.head == 0
        self.c = c
        C, R = c.d, c.emb_rank
        self.emb = nn.Embedding(c.vocab, R)
        nn.init.uniform_(self.emb.weight, -0.5 * R ** -0.5, 0.5 * R ** -0.5)
        self.emb_proj = nn.Parameter(torch.randn(R, C) * C ** -0.5)
        self.out_proj = nn.Parameter(torch.randn(R, C) * C ** -0.5) if c.out_proj else None
        self.ln0 = nn.LayerNorm(C)
        self.ln_out = nn.LayerNorm(C)
        self.blocks = nn.ModuleList([Block(c, 0, c.loops)])
        self.vecs = nn.ModuleList(Vectors(C, C // c.head, i, c.loops) for i in range(c.loops))
        self.gains = nn.ModuleList(Gains(C, self.blocks[0].F) for _ in range(c.loops))

    def n_states(self):
        return 1 if self.c.shared_state else self.c.loops

    def init_state(self, B: int, device, grad: bool = False):
        """Recurrent state: token-shift inputs of both mixers and the WKV matrix, one dict per pass
        (or per unique block with shared_state). grad=True keeps the graph through it (BPTT training)."""
        C, H, N = self.c.d, self.c.d // self.c.head, self.c.head
        z = lambda *s: torch.zeros(*s, device=device)
        out = [{"att_x": z(B, C), "ffn_x": z(B, C), "S": z(B, H, N, N)} for _ in range(self.n_states())]
        if grad:
            for st in out:
                st["_grad"] = True
        return out

    @staticmethod
    def detach_state(state):
        """Truncate BPTT at a window boundary: keep the values, drop the graph."""
        for st in state:
            for k in ("att_x", "ffn_x", "S"):
                st[k] = st[k].detach()

    def _write_back(self, st):
        c = self.c
        if c.state_clip:
            st["S"] = st["S"].clamp(-c.state_clip, c.state_clip)
        if c.state_bits_mat:
            st["S"] = quant_state(st["S"], c.state_bits_mat, (-2, -1), c.scale16)
        if c.state_bits_vec:
            st["att_x"] = quant_state(st["att_x"], c.state_bits_vec, (-1,), c.scale16)
            st["ffn_x"] = quant_state(st["ffn_x"], c.state_bits_vec, (-1,), c.scale16)

    def _token(self, x, state):
        v_first = None
        for i in range(self.c.loops):
            st = state[0 if self.c.shared_state else i]
            x, v_first = self.blocks[0](x, self.vecs[i], v_first, i == 0, self.gains[i], st)
            self._write_back(st)
        return x

    def compile_token_step(self, mode: str | None = None):
        """torch.compile the per-token step for the sequential (BPTT) path."""
        self._token_c = torch.compile(self._token, dynamic=False, mode=mode)

    @contextlib.contextmanager
    def quant_cache(self):
        """Materialize a differentiable quantized weight once per sequence."""
        mods = [m for m in self.modules() if isinstance(m, QLinear)]
        for m in mods:
            m._wq = m.qweight()
        try:
            yield
        finally:
            for m in mods:
                m._wq = None

    def hidden(self, idx, state=None):
        """Return the hidden sequence before the output norm."""
        x = self.ln0(self.embed(idx))
        if not self.c.shared_state and state is None:
            v_first = None
            for i in range(self.c.loops):
                x, v_first = self.blocks[0](x, self.vecs[i], v_first, i == 0, self.gains[i])
            return x
        if state is None:
            state = self.init_state(len(idx), idx.device, grad=torch.is_grad_enabled())
        step = getattr(self, "_token_c", self._token)
        with self.quant_cache():
            return torch.cat([step(x[:, t:t + 1], state) for t in range(idx.size(1))], dim=1)

    def forward(self, idx, state=None):
        return self.logits(self.hidden(idx, state))

    def emb_table(self):
        # Tied vocabulary scales stay in FP32 even on the final W13 path.
        return int_weight(self.emb.weight, 4)

    def embed(self, idx):
        e = F.embedding(idx, self.emb_table())
        return e @ self.emb_proj.to(e.dtype)

    def logits(self, x):
        x = self.ln_out(x)
        P = self.out_proj if self.out_proj is not None else self.emb_proj
        x = F.linear(x, P.to(x.dtype))
        return F.linear(x, self.emb_table().to(x.dtype))


@torch.no_grad()
def int8_side_params(model):
    """Round side tensors in place. Use one scale per matrix row or one per vector."""
    block = {id(m.weight) for m in model.modules() if isinstance(m, QLinear)}
    for p in model.parameters():
        if id(p) in block or p is model.emb.weight:
            continue
        peak = p.abs().amax(-1, keepdim=True) if p.ndim >= 2 else p.abs().amax()
        scale = f16(peak.clamp(min=1e-12) / 127, model.c.scale16)
        p.copy_((p / scale.masked_fill(scale == 0, 1)).round().clamp(-127, 127) * scale)
    return model
