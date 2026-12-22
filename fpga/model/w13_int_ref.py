"""Integer reference for W13. The default weights live in weights/w13.

Pass a NumPy state dictionary for synthetic tests or set W13_MODEL_ROOT
to a local directory containing the matching model and tokenizer.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

OUT_DIR   = Path(__file__).resolve().parent
DEFAULT_ROOT = OUT_DIR.parents[1] / "weights/w13"
MODEL_ROOT = Path(os.environ.get("W13_MODEL_ROOT", DEFAULT_ROOT)).expanduser()
CKPT_PATH = MODEL_ROOT / "model.npz"
if not CKPT_PATH.is_file() and "W13_MODEL_ROOT" in os.environ:
    CKPT_PATH = MODEL_ROOT / "models/w13_L1x3_headB.pt"
TOK_PATH  = MODEL_ROOT / "data_raw/tokenizer.json"

D, HEAD, N_HEADS, F, RANK, VOCAB, PASSES = 320, 16, 20, 1280, 128, 4096, 8
Q = 11          # Q20.11 signed int32 activations (1.0 = 2048)
ONE = 1 << Q    # 2048

def sat32(x: np.ndarray | int) -> np.ndarray | int:
    return np.clip(x, -2147483648, 2147483647).astype(np.int32) if isinstance(x, np.ndarray) else max(-2147483648, min(2147483647, int(x)))

def sat8(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -127, 127).astype(np.int32)

def rshift_round(x: np.ndarray | int, sh: int):
    if sh <= 0:
        return x << (-sh)
    return (x + (1 << (sh - 1))) >> sh

def quant_act_pow2(x_q11: np.ndarray) -> Tuple[np.ndarray, int]:
    """Power-of-2 symmetric INT8 quantization: ZERO hardware division!
    Returns (x_i8 in [-127,127], sh >= 0) such that x_q11 ~= x_i8 << sh.
    """
    amax = int(np.max(np.abs(x_q11)))
    if amax <= 127:
        sh = 0
    else:
        # smallest sh such that (amax >> sh) <= 127
        sh = (amax.bit_length() - 7)
        if (amax >> sh) > 127:
            sh += 1
    q = sat8(rshift_round(x_q11.astype(np.int64), sh))
    return q.astype(np.int32), sh

def encode_mantissa_shift(scales: np.ndarray) -> Tuple[np.ndarray, int]:
    """Encode positive float32 row scales into uint16 mantissa (0..32767) + shared shift.
    scale ~= mantissa * 2^(-mat_sh).
    """
    smax = float(np.max(scales))
    if smax <= 0.0:
        return np.zeros(scales.shape, dtype=np.int32), 15
    # Choose mat_sh so smax * 2^mat_sh <= 32767
    mat_sh = int(math.floor(math.log2(32767.0 / smax)))
    mat_sh = max(0, min(28, mat_sh))
    m = np.clip(np.round(scales * (2.0 ** mat_sh)), 0, 32767).astype(np.int32)
    return m, mat_sh

def build_luts() -> Dict[str, np.ndarray]:
    """256-entry integer LUTs (stored in ROM / small combinational tables)."""
    # idx in 0..255 represents x = (idx - 128) / 16.0 in [-8.0, +7.9375]
    xs = (np.arange(256, dtype=np.float64) - 128.0) / 16.0
    sig = np.clip(np.round((1.0 / (1.0 + np.exp(-xs))) * ONE), 0, ONE).astype(np.int32)
    tnh = np.clip(np.round(np.tanh(xs) * ONE), -ONE, ONE).astype(np.int32)
    # RWKV-7 decay: input z = w0 + w2(tanh(w1(xw))), w = -softplus(-z) - 0.5, decay = exp(-exp(w))
    sp = np.log1p(np.exp(-np.abs(-xs))) + np.maximum(-xs, 0.0)
    w_val = -sp - 0.5
    dec = np.clip(np.round(np.exp(-np.exp(w_val)) * ONE), 1, ONE).astype(np.int32)
    return {"sigmoid": sig, "tanh": tnh, "decay": dec}

def lut_lookup(lut: np.ndarray, x_q: np.ndarray) -> np.ndarray:
    # Q20.11 (1.0 = 2048) -> step 1/16 = 128 LSBs (2^7) -> idx = (x_q >> 7) + 128
    idx = np.clip((x_q >> 7) + 128, 0, 255)
    return lut[idx]

def int_isqrt(n: int) -> int:
    """Bit-exact integer square root (floor(sqrt(n))), 1-to-1 with restoring/binary Verilog sqrt."""
    if n <= 0:
        return 0
    return math.isqrt(int(n))

def int_layernorm(x_q: np.ndarray, w_q: np.ndarray, b_q: np.ndarray) -> np.ndarray:
    """Pure integer LayerNorm for N=320 in Q20.11."""
    s = int(np.sum(x_q, dtype=np.int64))
    mean = (s * 205) >> 16
    diff = x_q.astype(np.int64) - mean
    sq_sum = int(np.sum(diff * diff, dtype=np.int64))
    var_q22 = (sq_sum * 205) >> 16
    std_q11 = max(int_isqrt(var_q22 + 42), 1) # eps=1e-5 -> 42 in Q22
    norm_q11 = (diff << Q) // std_q11
    out = ((norm_q11 * w_q.astype(np.int64)) >> Q) + b_q.astype(np.int64)
    return sat32(out)

def int_groupnorm(y_q: np.ndarray, w_q: np.ndarray, b_q: np.ndarray) -> np.ndarray:
    """Pure integer GroupNorm (20 heads x 16 channels, eps = 64e-5 = 2684 in Q22)."""
    out = np.empty(D, dtype=np.int32)
    eps_q22 = int(round(64e-5 * ONE * ONE))
    for h in range(N_HEADS):
        sl = slice(h * HEAD, (h + 1) * HEAD)
        yh = y_q[sl].astype(np.int64)
        mean = int(np.sum(yh)) >> 4
        diff = yh - mean
        var_q22 = int(np.sum(diff * diff)) >> 4
        std_q11 = max(int_isqrt(var_q22 + eps_q22), 1)
        norm_q11 = (diff << Q) // std_q11
        out[sl] = sat32(((norm_q11 * w_q[sl].astype(np.int64)) >> Q) + b_q[sl].astype(np.int64))
    return out

def int_l2_norm_heads(x_q11: np.ndarray) -> np.ndarray:
    """Pure integer per-head L2 normalization (20 heads x 16) in Q20.11."""
    out = np.empty(D, dtype=np.int32)
    for h in range(N_HEADS):
        sl = slice(h * HEAD, (h + 1) * HEAD)
        xh = x_q11[sl].astype(np.int64)
        sq = int(np.sum(xh * xh))
        norm = max(int_isqrt(sq), 1)
        out[sl] = sat32((xh << Q) // norm)
    return out

class W13IntegerChipModel:
    def __init__(self, ckpt_path: Path = CKPT_PATH, *, sd=None):
        if sd is None:
            if not ckpt_path.is_file():
                raise FileNotFoundError("Set W13_MODEL_ROOT for a trained run or use sim/synthetic.py")
            if ckpt_path.suffix == ".npz":
                with np.load(ckpt_path, allow_pickle=False) as archive:
                    sd = dict(archive)
            else:
                import torch
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                sd = {k: v.detach().cpu().float().numpy() for k, v in ck["state"].items()}
        self.luts = build_luts()

        # Quantize 14 block INT4 matrices -> (q4 int8[-7..7], scale_m uint16, mat_sh int)
        self.blk: Dict[str, Tuple[np.ndarray, np.ndarray, int]] = {}
        for name in ["receptance", "key", "value", "output", "ffn_key", "ffn_value",
                     "w1", "w2", "a1", "a2", "v1", "v2", "g1", "g2"]:
            w = sd[f"blocks.0.{name}.weight"]
            amax = np.max(np.abs(w), axis=-1)
            sf = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float32)
            q = np.clip(np.round(w / np.maximum(sf[:, None], 1e-12)), -7, 7).astype(np.int32)
            sm, msh = encode_mantissa_shift(sf)
            self.blk[name] = (q, sm, msh)

        # Vocabulary table (4096 x 128 INT4) + emb_proj (128 x 320 INT8) + out_proj (128 x 320 INT8)
        ew = sd["emb.weight"]
        eamax = np.max(np.abs(ew), axis=-1)
        esf = np.where(eamax > 0, eamax / 7.0, 1.0).astype(np.float32)
        self.emb_q = np.clip(np.round(ew / np.maximum(esf[:, None], 1e-12)), -7, 7).astype(np.int32)
        self.emb_sm, self.emb_msh = encode_mantissa_shift(esf)

        for pname in ["emb_proj", "out_proj"]:
            pw = sd[pname]
            pamax = np.max(np.abs(pw), axis=-1)
            psf = np.where(pamax > 0, pamax / 127.0, 1.0).astype(np.float32)
            pq = np.clip(np.round(pw / np.maximum(psf[:, None], 1e-12)), -127, 127).astype(np.int32)
            psm, pmsh = encode_mantissa_shift(psf)
            setattr(self, pname, (pq, psm, pmsh))

        # Side vectors stored directly in Q20.11 (quantized via INT8 + scale as in W13 deploy-exact)
        self.side: Dict[str, np.ndarray] = {}
        for k in sd:
            if k.startswith(("ln0.", "ln_out.", "vecs.", "gains.")):
                v = sd[k]
                amax = float(np.max(np.abs(v)))
                sf = float(np.float16(amax / 127.0)) if amax > 0 else 1.0
                q8 = np.clip(np.round(v / max(sf, 1e-12)), -127, 127).astype(np.float32) * sf
                self.side[k] = sat32(np.round(q8 * ONE))

    def dot(self, name: str, weights: np.ndarray, vector: np.ndarray) -> np.ndarray:
        """Override this one operation to drive the three ASIC fabrics."""
        return (weights @ vector).astype(np.int64)

    def matvec_int4(self, name: str, x_q11: np.ndarray, gain_q11: np.ndarray | None = None) -> np.ndarray:
        q, sm, msh = self.blk[name]
        xi8, ash = quant_act_pow2(x_q11)
        # Integer dot product (exact Verilog 64-MAC sum)
        acc = self.dot(name, q, xi8)
        # Convert to Q20.11: acc * sm * 2^(ash - msh)
        # Note: x_q11 ~= xi8 * 2^ash, so acc is already in Q20.11 shifted by -ash!
        # True Q20.11 output = (acc * sm) >> (msh - ash)
        sh = msh - ash
        y = rshift_round(acc * sm.astype(np.int64), sh) if sh >= 0 else (acc * sm.astype(np.int64)) << (-sh)
        if gain_q11 is not None:
            y = (y * (ONE + gain_q11.astype(np.int64))) >> Q
        return sat32(y)

    def init_state(self) -> Dict:
        return {
            "S_q8": np.zeros((N_HEADS, HEAD, HEAD), dtype=np.int32),
            "S_sh": np.zeros(N_HEADS, dtype=np.int32),
            "att_x": np.zeros(D, dtype=np.int32),
            "ffn_x": np.zeros(D, dtype=np.int32),
        }

    def step_token(self, tid: int, st: Dict) -> Tuple[np.ndarray, int]:
        hr_i8, sh_l, relu2_nz = self.step_features(tid, st)
        return self.score_features(hr_i8, sh_l), relu2_nz

    def step_features(self, tid: int, st: Dict) -> Tuple[np.ndarray, int, int]:
        """Advance the recurrent state once and produce the FPGA input."""
        # 1. Embed: emb[tid] (128 INT4) * emb_scale -> emb_proj (128 x 320 INT8)
        eq = self.emb_q[tid].astype(np.int64)
        # e_q11 = (eq * emb_sm[tid]) << Q >> emb_msh
        sh_e = self.emb_msh - Q
        e_q11 = sat32(rshift_round(eq * int(self.emb_sm[tid]), sh_e) if sh_e >= 0 else (eq * int(self.emb_sm[tid])) << (-sh_e))

        ep_q, ep_sm, ep_msh = self.emb_proj
        # x = e_q11 @ W_ep  (128,) @ (128, 320) -> scale per row of ep (dim 128)
        # Multiply each row r of ep_q by (e_q11[r] * ep_sm[r] >> ep_msh)
        e_scaled = rshift_round(e_q11.astype(np.int64) * ep_sm.astype(np.int64), ep_msh)
        x = sat32(self.dot("emb_proj", ep_q.T, e_scaled))
        x = int_layernorm(x, self.side["ln0.weight"], self.side["ln0.bias"])

        v_first = np.zeros(D, dtype=np.int32)
        relu2_nz = 0

        for p in range(PASSES):
            vp = lambda n: self.side[f"vecs.{p}.{n}"]
            gp = lambda n: self.side[f"gains.{p}.{n}"]

            # Time-mix
            h_in = int_layernorm(x, vp("ln1_w"), vp("ln1_b"))
            xx = sat32(st["att_x"].astype(np.int64) - h_in.astype(np.int64))
            # Quantize att_x back to 8-bit power-of-2
            att_i8, att_sh = quant_act_pow2(h_in)
            st["att_x"] = sat32(att_i8 << att_sh)

            xr = sat32(h_in + ((xx.astype(np.int64) * vp("x_r")) >> Q))
            xw = sat32(h_in + ((xx.astype(np.int64) * vp("x_w")) >> Q))
            xk = sat32(h_in + ((xx.astype(np.int64) * vp("x_k")) >> Q))
            xv = sat32(h_in + ((xx.astype(np.int64) * vp("x_v")) >> Q))
            xa = sat32(h_in + ((xx.astype(np.int64) * vp("x_a")) >> Q))
            xg = sat32(h_in + ((xx.astype(np.int64) * vp("x_g")) >> Q))

            r = self.matvec_int4("receptance", xr, gp("r"))
            w_pre = sat32(vp("w0") + self.matvec_int4("w2", lut_lookup(self.luts["tanh"], self.matvec_int4("w1", xw))))
            decay = lut_lookup(self.luts["decay"], w_pre) # Q20.11 in [1, 2048]
            k = self.matvec_int4("key", xk, gp("k"))
            v = self.matvec_int4("value", xv, gp("v"))
            if p == 0:
                vf_i8, vf_sh = quant_act_pow2(v)
                v_first = sat32(vf_i8 << vf_sh)
            else:
                v_gate = lut_lookup(self.luts["sigmoid"], sat32(vp("v0") + self.matvec_int4("v2", self.matvec_int4("v1", xv))))
                v = sat32(v + (((v_first.astype(np.int64) - v.astype(np.int64)) * v_gate) >> Q))

            a = lut_lookup(self.luts["sigmoid"], sat32(vp("a0") + self.matvec_int4("a2", self.matvec_int4("a1", xa))))
            g = self.matvec_int4("g2", lut_lookup(self.luts["sigmoid"], self.matvec_int4("g1", xg)))

            kk = int_l2_norm_heads(sat32((k.astype(np.int64) * vp("k_k")) >> Q))
            k = sat32((k.astype(np.int64) * (ONE + (((a.astype(np.int64) - ONE) * vp("k_a")) >> Q))) >> Q)

            # WKV-7 delta rule (pure integer per-head 16x16)
            y_wkv = np.empty(D, dtype=np.int32)
            for h in range(N_HEADS):
                sl = slice(h * HEAD, (h + 1) * HEAD)
                # Dequantize head state from SRAM INT8 << S_sh[h] into Q20.11 (int64)
                S = (st["S_q8"][h].astype(np.int64)) << int(st["S_sh"][h])
                rh = r[sl].astype(np.int64)
                dh = decay[sl].astype(np.int64)
                kh = k[sl].astype(np.int64)
                vh = v[sl].astype(np.int64)
                kkh = kk[sl].astype(np.int64)
                abh = ((kkh * a[sl].astype(np.int64)) >> Q)

                sa = (S @ (-kkh)) >> Q # (16,)
                S_new = ((S * dh[None, :]) >> Q) + ((sa[:, None] * abh[None, :]) >> Q) + ((vh[:, None] * kh[None, :]) >> Q)
                S_new = np.clip(S_new, -256 * ONE, 256 * ONE)
                y_wkv[sl] = sat32((S_new @ rh) >> Q)
                # Re-quantize S_new to INT8 + power-of-2 shift for SRAM storage
                s_i8, s_sh = quant_act_pow2(S_new)
                st["S_q8"][h] = s_i8
                st["S_sh"][h] = s_sh

            y_gn = int_groupnorm(y_wkv, vp("lnx_w"), vp("lnx_b"))
            # Bonus term per head
            rk = vp("r_k").astype(np.int64)
            for h in range(N_HEADS):
                sl = slice(h * HEAD, (h + 1) * HEAD)
                b_scalar = int(np.sum((((r[sl].astype(np.int64) * k[sl].astype(np.int64)) >> Q) * rk[sl]) >> Q))
                y_gn[sl] = sat32(y_gn[sl] + ((b_scalar * v[sl].astype(np.int64)) >> Q))

            x = sat32(x + self.matvec_int4("output", sat32((y_gn.astype(np.int64) * g.astype(np.int64)) >> Q), gp("o")))

            # Channel-mix (with exact ReLU^2 zero-skip)
            h_ffn = int_layernorm(x, vp("ln2_w"), vp("ln2_b"))
            xx_f = sat32(st["ffn_x"].astype(np.int64) - h_ffn.astype(np.int64))
            ffn_i8, ffn_sh = quant_act_pow2(h_ffn)
            st["ffn_x"] = sat32(ffn_i8 << ffn_sh)
            kf = sat32(h_ffn + ((xx_f.astype(np.int64) * vp("fx_k")) >> Q))
            fk_pre = self.matvec_int4("ffn_key", kf, gp("fk"))
            fk_pos = np.maximum(fk_pre, 0).astype(np.int64)
            fk = sat32((fk_pos * fk_pos) >> Q)
            relu2_nz += int(np.count_nonzero(fk))
            x = sat32(x + self.matvec_int4("ffn_value", fk, gp("fv")))

        # Output Head B: ln_out -> out_proj (128x320 INT8) -> emb^T (4096x128 INT4)
        x_out = int_layernorm(x, self.side["ln_out.weight"], self.side["ln_out.bias"])
        op_q, op_sm, op_msh = self.out_proj
        xo_i8, xo_sh = quant_act_pow2(x_out)
        hr_acc = self.dot("out_proj", op_q, xo_i8)
        sh_op = op_msh - xo_sh
        h_rank = sat32(rshift_round(hr_acc * op_sm.astype(np.int64), sh_op) if sh_op >= 0 else (hr_acc * op_sm.astype(np.int64)) << (-sh_op))

        hr_i8, hr_sh = quant_act_pow2(h_rank)
        return hr_i8, self.emb_msh - hr_sh, relu2_nz

    def score_features(self, hr_i8: np.ndarray, sh_l: int) -> np.ndarray:
        """Reference for the 4096 by 128 signed INT4 vocabulary projection."""
        l_acc = self.dot("emb", self.emb_q, hr_i8)
        logits_q11 = rshift_round(l_acc * self.emb_sm.astype(np.int64), sh_l) if sh_l >= 0 else (l_acc * self.emb_sm.astype(np.int64)) << (-sh_l)
        return logits_q11.astype(np.int32)
