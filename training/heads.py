"""W13 P3 matched-batch experiment. A retunes the final norm. B unties the
output projection. C mixes two distributions over the same vocabulary table.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Config, LoopedRWKV7


def q8(w):
    s = w.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127
    return w + ((w / s).round().clamp(-127, 127) * s - w).detach()


class Heads(nn.Module):
    def __init__(self, m: LoopedRWKV7):
        super().__init__()
        P = m.emb_proj.detach().clone()                 # (R, d): logits use x P^T
        self.ln = nn.ModuleDict({k: nn.LayerNorm(m.c.d) for k in "ABC"})
        for k in "ABC":
            self.ln[k].load_state_dict(m.ln_out.state_dict())
        self.register_buffer("P", P)                     # frozen tied projection (input side keeps using it)
        self.Pout = nn.Parameter(P.clone())
        self.P2 = nn.Parameter(P + 0.02 * P.std() * torch.randn_like(P))
        self.gw = nn.Parameter(torch.zeros(m.c.d))
        self.gb = nn.Parameter(torch.zeros(()))

    def logp(self, h, E):
        """h: trunk output before ln_out [N, d]; E: stored table [V, R]. Returns {head: log p [N, V]}."""
        xa = self.ln["A"](h)
        A = F.log_softmax(F.linear(F.linear(xa, self.P.to(h.dtype)), E).float(), -1)
        xb = self.ln["B"](h)
        Bp = F.log_softmax(F.linear(F.linear(xb, q8(self.Pout).to(h.dtype)), E).float(), -1)
        xc = self.ln["C"](h)
        l1 = F.log_softmax(F.linear(F.linear(xc, self.P.to(h.dtype)), E).float(), -1)
        l2 = F.log_softmax(F.linear(F.linear(xc, q8(self.P2).to(h.dtype)), E).float(), -1)
        g = torch.sigmoid(xc.float() @ q8(self.gw[None])[0].float() + self.gb)[:, None]
        C = torch.logaddexp(torch.log(g) + l1, torch.log1p(-g) + l2)
        return {"A": A, "B": Bp, "C": C, "_gate": g}


def export_b(trunk, heads):
    """Merge only head B with the original unrounded W12c shadow weights."""
    state = dict(trunk.state_dict())
    state["out_proj"] = heads.Pout
    state["ln_out.weight"] = heads.ln["B"].weight
    state["ln_out.bias"] = heads.ln["B"].bias
    model = LoopedRWKV7(Config.w13())
    model.load_state_dict(state)
    return model
