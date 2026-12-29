# Engineering notes

| topic | page |
|---|---|
| what runs on the card and what stays on the host | [OP_MAP.md](OP_MAP.md) |
| the released model: dimensions, inputs, control rate | [ARCHITECTURE.md](ARCHITECTURE.md) |
| the accuracy check, as registered | [GATES.md](GATES.md) |
| results, provenance and precision notes | [RESULTS.md](RESULTS.md) |
| records shipped and left out | [EVIDENCE.md](EVIDENCE.md) |

## Precision, in short

- `accurate` builds LayerNorm from fp32 ops, because the fused `ttnn.layer_norm` at `18b718f8` was less accurate on
  random fp32 rows (`m1/probe_ops.txt`). `fast` uses the fused op.
- `fast` fails all 8 policy rows. The likely cause is its HiFi2 matmuls; it was not isolated by an ablation on the
  model.

## Next

A trained world model is needed before the NO-DATA rows (GATES.md sections 4.3 to 4.5) can be scored. The authors
released none.
