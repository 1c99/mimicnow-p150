import json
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


def rep(name, ref, o):
    d = o.double() - ref.double()
    print(json.dumps({"v": name, "max_abs": float(d.abs().max()), "rms": float(d.pow(2).mean().sqrt())}), flush=True)


W = 2048
g, b = torch.randn(W) * 0.5 + 1, torch.randn(W) * 0.1
for scale, shift in ((3.0, 0.5), (1.0, 0.0), (0.05, 0.0)):
    xl = torch.randn(64, W) * scale + shift
    ref = torch.nn.functional.layer_norm(xl.double(), (W,), g.double(), b.double(), 1e-5)
    ref1 = torch.nn.functional.layer_norm(xl.double(), (W,), None, None, 1e-5)
    tag = f"s{scale}"
    variants = {
        "default": None,
        "welford": ttnn.LayerNormDefaultProgramConfig(use_welford=True),
        "legacy_red": ttnn.LayerNormDefaultProgramConfig(legacy_reduction=True),
    }
    for k, pc in variants.items():
        try:
            kw = {} if pc is None else {"program_config": pc}
            o = ttnn.layer_norm(up(xl), weight=up(g.reshape(1, -1)), bias=up(b.reshape(1, -1)), epsilon=1e-5,
                                compute_kernel_config=cfg(), **kw)
            rep(f"{tag}_{k}_affine", ref, ttnn.to_torch(o).float())
            o = ttnn.layer_norm(up(xl), epsilon=1e-5, compute_kernel_config=cfg(), **kw)
            rep(f"{tag}_{k}_plain", ref1, ttnn.to_torch(o).float())
        except Exception as e:  # noqa: BLE001
            print(json.dumps({"v": f"{tag}_{k}", "error": str(e)[:300]}))
    # composite: mean and var via matmul with a constant column (HiFi4, fp32 acc)
    try:
        xd = up(xl)
        ones = up(torch.full((W, 32), 1.0 / W), f32)
        mu = ttnn.linear(xd, ones, compute_kernel_config=cfg(), dtype=f32)[:, :1]
        xc = ttnn.subtract(xd, mu)
        var = ttnn.linear(ttnn.multiply(xc, xc), ones, compute_kernel_config=cfg(), dtype=f32)[:, :1]
        inv = ttnn.rsqrt(ttnn.add(var, 1e-5))
        y = ttnn.multiply(xc, inv)
        rep(f"{tag}_matmulstats_plain", ref1, ttnn.to_torch(y).float())
        y2 = ttnn.add(ttnn.multiply(y, up(g.reshape(1, -1))), up(b.reshape(1, -1)))
        rep(f"{tag}_matmulstats_affine", ref, ttnn.to_torch(y2).float())
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"v": f"{tag}_matmulstats", "error": str(e)[:300]}))
    # composite with ttnn.mean
    try:
        xd = up(xl)
        mu = ttnn.mean(xd, dim=-1, keepdim=True)
        xc = ttnn.subtract(xd, mu)
        var = ttnn.mean(ttnn.multiply(xc, xc), dim=-1, keepdim=True)
        y = ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(var, 1e-5)))
        rep(f"{tag}_ttnnmean_plain", ref1, ttnn.to_torch(y).float())
    except Exception as e:  # noqa: BLE001
        print(json.dumps({"v": f"{tag}_ttnnmean", "error": str(e)[:300]}))
ttnn.close_device(dev)
