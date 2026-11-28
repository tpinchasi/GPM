# A text-to-image model on a rented machine with a card (S16, D183, D208)

The image comes from a private registry; the weights come from the hub, fetched by the pool's agent.

What it checks:
- The plan prices one machine big enough.
- The provider pulls the private image with the operator's pull-only registry login.
- The pool installs its agent before the server can answer, and the agent fetches the weights from the hub, resuming a cut transfer.
- The pool's start-up script runs the build's `start` once the weights are all there. The machine serves once the image's /health answers, with its weights on the card.
- A 1024x1024 picture in 4 steps comes back as a PNG through `/v1/predict`. It is timed and saved to ./out.
- Two requests at once are answered one after the other.
- Ending the workload releases the machine.
- What it spent, against the cap.

| | |
|---|---|
| Spends | One rented machine with a large card: a 4 GB image and about 34 GB of weights to download |
| Needs | Containers on, the server image in the catalog with its `weights`, a pull-only registry login, the hub's read-only token |

```sh
python check.py --model flux-schnell --spend-up-to 2
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Why the weights are not in the image

An earlier version of this check baked the weights into the image, 38 GB in 15 layers. The image never started on a rented machine.

The cause, from a test rental:
- GitHub's registry serves each layer through a link valid for 5 to 10 minutes.
- Its storage closes the connection at that moment, with no error.
- The machine downloaded at about 20 Mbps, though it was advertised at 561.

A 4 to 10 GB layer could not arrive within one link. The provider's Docker retries a layer, and on that machine it never got further.

The pool's agent fetches hub files in a way that resumes after a cut. So the image now carries only the server (D208).

## Setting it up

1. **The server image**, once: [../text-to-image-server](../text-to-image-server) built and pushed. It needs a token that may push (`docker login ghcr.io`).

   ```sh
   docker buildx build --platform linux/amd64 -t ghcr.io/<you>/text-to-image:server --push ../text-to-image-server
   ```

   Name it in the catalog by the digest the push prints. It carries no weights, so it may be public. If it is private:

2. **Give the pool a pull-only login for the registry.** Either:
   - on the console: Models → Add a trained model → Container → Private registries; or
   - with `PUT /pool/containers/registry-logins`.

   Use a token that can only pull (on GitHub, a classic token with `read:packages` alone). The pool hands it only to the provider's create call (D183).

3. **Give the pool the hub's read-only token.** FLUX.1-schnell is gated: accept its terms on the hub. Then save a read token, either:
   - on the console: Models → Add model → the hub's tokens; or
   - with `PUT /pool/models/hub-credential` and `{"read_token": ...}`.

   The pool places it only on a machine whose agent fetches from the hub (D184, D208), as an owner-only file for the agent.

4. **The pool's file**, through `gpm config apply`. Turn containers on first, with `PATCH /pool/containers`.

   ```yaml
   catalog:
     flux-schnell:
       variants:
         - tag: "ghcr.io/<you>/text-to-image@sha256:<the server image's digest>"
           engine: container
           port: 8080
           # Vast and RunPod start a machine with their own command: the build says how its server starts.
           # The server reads GPM_WEIGHTS, where the pool's agent put the weights.
           start: ["python", "/app/server.py", "--port", "8080"]
           needs: { card: true }
           weights:
             hub: black-forest-labs/FLUX.1-schnell
             include: [model_index.json, "scheduler/*", "text_encoder/*", "text_encoder_2/*",
                       "tokenizer/*", "tokenizer_2/*", "transformer/*", "vae/*"]
           # No size_gb: the pool reads it as weights to fit on the card (38 GB would ask for a card
           # of 51 GB); the card is chosen by min_gpu_memory_gb below.
   rented:
     engine: container             # a pool rents one engine at a time
     models: [flux-schnell]        # a container build alone
     offer_policy: { min_gpu_memory_gb: 40, min_disk_gb: 100, max_all_in_hourly: 0.80 }
   ```

   **Card:** 40 GB or more holds FLUX.1-schnell's weights (about 34 GB) with room to make a picture. A smaller card would have to move its weights between the card and memory for every picture.

   **Disk:** holds the image and the weights.

   **Download speed:** the pool judges each offer by the speed it has measured, not the speed advertised. It gives up a machine whose download falls under `rented.teardown.min_pull_mbps`.

   **Time limits:** the image download must fit in `rented.teardown.max_starting_minutes` (default 10), and the weights download plus the load in `max_preparing_minutes` (default 30). At 300 Mbps, 34 GB takes about 15 minutes. On slower markets, raise both under `rented.teardown`.

## Last run

_Filled in from the live check before the release._
