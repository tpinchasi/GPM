# An image classifier from the model hub, served from the operator's own machine (S15, D179, D205)

What it checks, through the control API as the console's Add a trained model does:
  1. Inspect: the pool reads the hub file's inputs and outputs without running it — a file in a
     folder of its repository (`onnx/model.onnx`, D205).
  2. Test: the declaration (a 224x224 RGB picture, ImageNet's normalisation, 1000 labelled scores)
     held to the file. Then Add: the model, on the host given.
  3. The host fetches it, its agent's ONNX server runs a made-up input, and it serves.
  4. A photo of a cat, sent as base64, answers its top three labels — through the SDK's
     `predict()`, with the host and route that answered.

The answer itself is printed against the one expected; on a Mac the ONNX server runs on CoreML,
which can answer wrongly (docs/trained-models.md, Known issues) — so a wrong label is reported, and
does not fail the check. With `onnxruntime` installed here, the processor's answer for the same
file and picture is printed beside it.

Needs a `local` or `fixed` host on the `onnx` engine. Spends nothing; the model stays in the
pool's catalog afterwards (remove it from `pool.yaml` with `gpm config apply`).

| | |
|---|---|
| Spends | Nothing |
| Needs | a host on the `onnx` engine |

```sh
python check.py --host mac-onnx
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207), gpm-agent 0.22.0 (before D207), a Mac (Apple silicon): 3 passed; served 30 s after it was added. The pool answered "barbershop" 0.585 for the cat; the processor, from the same file and picture, "tiger cat" 0.413 — CoreML's known issue.
