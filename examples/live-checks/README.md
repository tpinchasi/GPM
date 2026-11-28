# Live checks

Programs that check a running pool end to end, on real machines and real providers — what the
test suite, which runs against fakes, cannot. Each folder is one check: its code, the plans and
declarations it sends, and the pictures it uses, named by URL with their checksum (nothing binary
is kept in git). Each is also an example of the feature it checks, written to be read.

They are run by hand, before a release and after a change to what they cover. **Anything that
can spend refuses to start without `--spend-up-to`**, the most it may spend, and holds itself to
it — through the workload's lease for rented machines, and by adding up what each answer cost for
hosted APIs. A check that creates a workload ends it, even when a check fails.

```sh
cd examples/live-checks
pip install "gpm-client" pillow       # numpy and onnxruntime too, for 09's comparison
export GPM_URL=http://127.0.0.1:8080          # the router
export GPM_API_KEY=...                        # an app key
export GPM_CONTROL_URL=http://127.0.0.1:8081  # the control API
export GPM_ADMIN_KEY=...                      # an admin key: operator checks only
```

The console checks (04, 05) type the admin key into the console's sign-in form: give them a
temporary one (`gpm key create --role admin --label live-check`, then `gpm key revoke`).

| Check | What it covers | Spends |
|---|---|---|
| [01-plan-check](01-plan-check) | A serving plan read back against the live market: timeline, conditions, the most it can spend, warnings; the served schema | Nothing |
| [02-request-options](02-request-options) | `X-GPM-Priority`, `X-GPM-Keep-On`, `X-GPM-Route` on the shared pool; refusals with no source left; stats by option | Nothing |
| [03-reserved-workers](03-reserved-workers) | A workload on reserved workers of the operator's machines: it lives, its key works at once, its first call | Nothing |
| [04-console-plan-builder](04-console-plan-builder) | The console's plan builder, JSON and Code tabs, readback, Change serving plan… | Nothing |
| [05-plan-chat](05-plan-chat) | The console's plan chat: answers, refusals, one at a time, cancel, Undo | Nothing |
| [06-hosted-options](06-hosted-options) | A hosted API with and without options, streamed and not; the SDK's options | Cents |
| [07-rented-with-a-serving-plan](07-rented-with-a-serving-plan) | One rental: a hosted stop-gap, the substitute, a spend rule, when_full, a time window added live | One machine, ~30 min |
| [08-steady-switch](08-steady-switch) | A rule's switch from an interruptible machine to an on-demand one, make-before-break | Two machines |
| [09-onnx-classifier](09-onnx-classifier) | An ONNX image classifier from the hub (a file in a folder), on the operator's machine | Nothing |
| [10-onnx-rented](10-onnx-rented) | The same classifier on a rented machine with a card | One small machine |
| [11-container-on-own-machine](11-container-on-own-machine) | A text-to-image container run by the operator's own agent, and how the agent runs it | Nothing |
| [12-text-to-image-rented](12-text-to-image-rented) | FLUX.1-schnell on a rented machine: the image from a private registry, its weights from the hub through the pool's agent | One large machine |
| [text-to-image-server](text-to-image-server) | The image 11 and 12 run: any diffusers text-to-image pipeline behind `/v1/predict` | — |

[live.py](live.py) is what they share: the addresses and keys, a check that says what it saw, and
the few calls each makes.
