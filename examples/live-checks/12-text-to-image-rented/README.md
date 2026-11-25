# A text-to-image model baked into a private image, on a rented machine with a card (S16, D183)

What it checks: the plan prices one machine big enough; the provider pulls the private image with
the operator's pull-only registry login; the pool runs the build's `start` after the dead-man
timer is armed; the machine serves once the image's /health answers (its weights on the card);
a 1024x1024 picture in 4 steps comes back as a PNG through `/v1/predict` (timed, and saved to
./out); two at once are answered one after the other; ending it releases the machine; what it
spent, against the cap.

Needs, in the pool (see README.md): containers on; the image from bake.py in the catalog by digest
as a `container` build with its `port` and `start`; the rented section renting it
(`engine: container`, the model alone in `models`), on a search for a card that holds it; and a
pull-only login for its registry. Spends one rented machine — its download included — capped at
--spend-up-to by the workload's lease.

| | |
|---|---|
| Spends | One rented machine with a large card, and its 40 GB download |
| Needs | containers on, the baked image in the catalog and the rented section, a pull-only registry login |

```sh
python bake.py --image ghcr.io/<you>/text-to-image
python check.py --model flux-schnell --spend-up-to 2
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Setting it up

1. **The weights, once.** Accept the model's terms on the hub, sign in (`hf auth login`) and to
   the registry with a token that may push (`docker login ghcr.io`), then:

   ```sh
   python bake.py --image ghcr.io/<you>/text-to-image --repo black-forest-labs/FLUX.1-schnell
   ```

   It prints the image by digest. Keep the image **private**: its weights came with your hub login.

2. **A pull-only login for the registry**, on the console (Models → Add a trained model →
   Container → Private registries) or `PUT /pool/containers/registry-logins`: a token that can only
   pull (GitHub: a classic token with `read:packages` alone). The pool hands it only to the
   provider's create call (D183).

3. **The pool's file**, through `gpm config apply` (containers on first: `PATCH /pool/containers`):

   ```yaml
   catalog:
     flux-schnell:
       variants:
         - tag: "ghcr.io/<you>/text-to-image@sha256:<the digest bake.py printed>"
           engine: container
           port: 8080
           # Vast and RunPod start a machine with their own command: the build says how its server starts.
           start: ["python", "/app/server.py", "--model", "/weights", "--port", "8080"]
           needs: { card: true }
   rented:
     engine: container             # a pool rents one engine at a time
     models: [flux-schnell]        # a container build alone
     offer_policy: { min_gpu_memory_gb: 40, min_disk_gb: 100, max_all_in_hourly: 0.80 }
   ```

   A card of 40 GB or more holds FLUX.1-schnell's weights (about 34 GB) with room to make a
   picture; a smaller one would need its weights moved between the card and memory for every
   picture. The disk holds the image both as downloaded and unpacked.

## Last run

_Filled in from the live check before the release._
