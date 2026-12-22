"""Local tensor implementation of the RWKV-7 state equation and a CUDA adapter."""

import torch


def wkv7_reference(r, w, k, v, a, b, state=None, return_state=False):
    """Update a value-by-key matrix per head, with inputs shaped [batch, time, heads, width]."""
    with torch.autocast(r.device.type, enabled=False):
        batch, _, heads, width = r.shape
        memory = (r.new_zeros((batch, heads, width, width), dtype=torch.float32)
                  if state is None else state.float())
        decay = torch.exp(-w.float().exp())
        columns = [x.float().unbind(1) for x in (r, decay, k, v, a, b)]
        output = []
        for read, forget, key, value, left, right in zip(*columns):
            correction = memory @ left.unsqueeze(-1)
            memory = memory * forget.unsqueeze(-2) + correction @ right.unsqueeze(-2)
            memory = memory + value.unsqueeze(-1) @ key.unsqueeze(-2)
            output.append((memory @ read.unsqueeze(-1)).squeeze(-1))
        y = torch.stack(output, dim=1).to(r.dtype)
        return (y, memory) if return_state else y


@torch.compiler.disable
def wkv7(r, w, k, v, a, b, heads):
    """Only W8 uses the parallel CUDA path. The external package supplies the kernel."""
    shape = (*r.shape[:2], heads, r.size(-1) // heads)
    if r.is_cuda:
        from fla.ops.rwkv7 import chunk_rwkv7
        dtype = torch.bfloat16 if torch.is_autocast_enabled() else r.dtype
        inputs = [x.reshape(shape).to(dtype) for x in (r, -w.float().exp(), k, v, a, b)]
        out, _ = chunk_rwkv7(*inputs, scale=1.0, initial_state=None,
                             output_final_state=False, lower_bound=-0.62)
    else:
        out = wkv7_reference(*(x.reshape(shape) for x in (r, w, k, v, a, b)))
    return out.reshape_as(r).clone()
