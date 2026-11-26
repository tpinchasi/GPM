# An ONNX classifier from the model hub on a rented machine with a card (S16, D179, D205)

The pool rents a machine from a plain Python image, its agent installs ONNX Runtime's CUDA set for
the card it finds, fetches the model from the hub, runs a made-up input, and the machine serves.
What it checks: the plan prices one machine; the workload serves; a photo of a cat answers its top
three labels from the rented machine (`steady/rented`, a CUDA runtime) — and the top label is a
cat's; ending it releases the machine; what it spent, against the cap.

Needs the pool's rented section to rent ONNX machines for this model:

    rented:
      engine: onnx
      models: [image-classes-hub]

(see ../09-onnx-classifier for the model's declaration). Spends one small rented machine, capped at
--spend-up-to by the workload's lease.

| | |
|---|---|
| Spends | One small rented machine |
| Needs | the rented section renting ONNX machines for the model |

```sh
python check.py --model image-classes-hub --spend-up-to 0.5
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

2026-11-26, gpm-server 0.59.0 (before D206 and D207): **failed — no rented ONNX machine ever started**, $0.089. Three machines on Vast and one on RunPod, from the default image `python:3.12.16-slim-bookworm`, each refused the pool's SSH key for its whole life (Vast: "double check your ssh key"; RunPod: `Permission denied (publickey)`), so the pool's agent was never installed, ONNX Runtime never came, and each was given up after 10 minutes. The same pool rents Ollama machines on both providers without trouble: the difference is the image and an engine with no start command of its own. Open; the next step is one rental with the machine's own boot log read.
