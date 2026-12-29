"""The two device precision profiles of docs/GATES.md section 3, as data (importable without ttnn).

- ``accurate`` (default): weights bf16; matmuls HiFi4 with fp32 accumulation; activations fp32 between layers (the
  uploaded inputs too); LayerNorm, SiLU, ELU and tanh in fp32; biases and LayerNorm affine parameters fp32.
- ``fast``: weights bf16; matmuls HiFi2 with fp32 accumulation; activations bf16 between layers (and the uploaded
  inputs); LayerNorm (ttnn.layer_norm) with fp32 accumulation; biases and affine parameters bf16.

In both, the input normalizers, the mirror pass and average and the action prior run on the host in fp32
(``tt.nets``).

How LayerNorm is computed in ``accurate`` (``ln = "composite"``): mean and biased variance with ``ttnn.mean`` over the
last dim, ``rsqrt``, and the affine parameters by broadcast multiply and add, all fp32. The fused ``ttnn.layer_norm``
at tt-metal 18b718f8 is not fp32-accurate on fp32 input: on random (64, 2048) rows its affine output is 2.2e-3 rms
from float64, the composite 6e-8 (dev/probe_ln.py, random inputs, before any device run of either network; record in
``packaging/evidence/p150/wavefive-r7-9700x/m1/probe_ops.txt``).
"""

from __future__ import annotations

from dataclasses import dataclass

TILE = 32


@dataclass(frozen=True)
class Profile:
    name: str
    fidelity: str  # matmul math fidelity (fp32 accumulation in both profiles)
    act: str  # ttnn dtype of activations between layers and of the uploaded inputs
    param: str  # ttnn dtype of biases and LayerNorm affine parameters
    ln: str  # "composite" (fp32 ops) or "fused" (ttnn.layer_norm, fp32 accumulation)
    weight: str = "bfloat16"


PROFILES = {
    "accurate": Profile("accurate", "HiFi4", "float32", "float32", "composite"),
    "fast": Profile("fast", "HiFi2", "bfloat16", "bfloat16", "fused"),
}


def pad_to_tile(n: int) -> int:
    return -(-n // TILE) * TILE
