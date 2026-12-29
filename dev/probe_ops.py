"""Op probe (development only, random inputs, no model): how the pinned ttnn computes the ops the MimicNow MLPs need.

    flock ~/.p150.lock timeout 600 nice -n 5 python3 -I dev/probe_ops.py

For each op: max and rms error against float64 torch on the same (fp32) input. Linear: is the fp32 activation used
at full precision by the matmul unit, or rounded on the way in (compared against fp64 with the input rounded to bf16 /
tf32 and the weight rounded to bf16)?
"""

import json
import os

import torch
import ttnn

torch.manual_seed(0)
dev = ttnn.open_device(device_id=0, l1_small_size=32768)
f32, bf16, TILE = ttnn.float32, ttnn.bfloat16, ttnn.TILE_LAYOUT


def cfg(fid="HiFi4"):
    return ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, fid), math_approx_mode=False,
                                            fp32_dest_acc_en=True, packer_l1_acc=True)


def up(t, dt=f32):
    return ttnn.from_torch(t, dtype=dt, layout=TILE, device=dev)


def err(name, ref, out):
    d = (out.double() - ref.double())
    r = {"op": name, "max_abs": float(d.abs().max()), "rms": float(d.pow(2).mean().sqrt()),
         "ref_rms": float(ref.double().pow(2).mean().sqrt())}
    print(json.dumps(r), flush=True)
    return r


x = torch.randn(64, 2048) * 2.0
xd = up(x)
for name, fn, ref in [
    ("elu_fp32", lambda t: ttnn.elu(t, alpha=1.0), torch.nn.functional.elu(x.double())),
    ("tanh_fp32", lambda t: ttnn.tanh(t, fast_and_approximate_mode=False), torch.tanh(x.double())),
    ("silu_fp32", ttnn.silu, torch.nn.functional.silu(x.double())),
    ("expm1_fp32", lambda t: ttnn.expm1(ttnn.minimum(t, 0.0)), torch.expm1(x.double().clamp(max=0))),
    ("exp_fp32", lambda t: ttnn.exp(ttnn.minimum(t, 0.0)), torch.exp(x.double().clamp(max=0))),
    ("relu_fp32", ttnn.relu, torch.relu(x.double())),
]:
    try:
        o = fn(xd)
        err(name, ref, ttnn.to_torch(o).float()) | {"dtype": str(o.dtype)}
        print("  out dtype", o.dtype)
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"op": name, "error": str(e)[:300]}))

# elu in bf16
xb = up(x, bf16)
o = ttnn.elu(xb, alpha=1.0)
err("elu_bf16_in", torch.nn.functional.elu(x.bfloat16().double()), ttnn.to_torch(o).float())

# LayerNorm fp32, gamma/beta as (1, W) tiles
g, b = torch.randn(2048) * 0.5 + 1, torch.randn(2048) * 0.1
xl = torch.randn(64, 2048) * 3 + 0.5
ref = torch.nn.functional.layer_norm(xl.double(), (2048,), g.double(), b.double(), 1e-5)
for lay in ("tile_1xW",):
    try:
        o = ttnn.layer_norm(up(xl), weight=up(g.reshape(1, -1)), bias=up(b.reshape(1, -1)), epsilon=1e-5,
                            compute_kernel_config=cfg())
        err(f"layer_norm_fp32_{lay}", ref, ttnn.to_torch(o).float())
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"op": f"layer_norm_{lay}", "error": str(e)[:300]}))
try:
    o = ttnn.layer_norm(up(xl, bf16), weight=up(g.reshape(1, -1), bf16), bias=up(b.reshape(1, -1), bf16),
                        epsilon=1e-5, compute_kernel_config=cfg())
    err("layer_norm_bf16_io", ref, ttnn.to_torch(o).float())
except Exception as e:  # noqa: BLE001
    print(json.dumps({"op": "layer_norm_bf16", "error": str(e)[:300]}))

# Linear: fp32 activations x bf16 weights
a = torch.randn(64, 1024)
w = torch.randn(1024, 512) / 32
wb = w.bfloat16().double()


def tf32(t):
    i = t.float().contiguous().view(torch.int32)
    return ((i + 0x1000) & ~0x1FFF).view(torch.float32)  # round to 10 mantissa bits


for fid in ("HiFi4", "HiFi2"):
    for adt in (f32, bf16):
        o = ttnn.to_torch(ttnn.linear(up(a, adt), up(w, bf16), compute_kernel_config=cfg(fid), dtype=f32)).float()
        r = {"fp32_in": a.double() @ wb, "bf16_in": a.bfloat16().double() @ wb, "tf32_in": tf32(a).double() @ wb}
        print(json.dumps({"op": f"linear_{fid}_{'fp32' if adt == f32 else 'bf16'}_act",
                          **{k: float((o.double() - v).abs().max()) for k, v in r.items()}}), flush=True)

# concat of tile-aligned widths
z, on = torch.randn(32, 32), torch.randn(32, 992)
o = ttnn.to_torch(ttnn.concat([up(z), up(on)], dim=-1)).float()
print(json.dumps({"op": "concat_32_992", "equal": bool(torch.equal(o, torch.cat((z, on), -1))),
                  "shape": list(o.shape)}))
print("TT_METAL_HOME", os.environ.get("TT_METAL_HOME") is not None)
ttnn.close_device(dev)
