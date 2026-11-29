# A text-to-image model on a rented machine with a card (S16, D183, D208)

The image comes from a registry by digest; the weights come from the hub, fetched by the pool's agent.

What it checks:
- The plan prices one machine big enough.
- The provider pulls the image by digest (a private one with the operator's pull-only registry login).
- The pool installs its agent before the server can answer, and the agent fetches the weights from the hub, resuming a cut transfer.
- The pool's start-up script runs the build's `start` once the weights are all there. The machine serves once the image's /health answers, with its weights on the card.
- A 1024x1024 picture in 4 steps comes back as a PNG through `/v1/predict`. It is timed and saved to ./out.
- Two requests at once are answered one after the other.
- Ending the workload releases the machine.
- What it spent, against the cap.

| | |
|---|---|
| Spends | One rented machine with a large card: a 10 GB image and about 30 GB of weights to download |
| Needs | Containers on, the build in the catalog with its `weights`, the hub's read-only token, `rented.ssh_key` for RunPod |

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

1. **The image: from a registry whose links outlive the download.** Rented machines pull each image layer in one request. GitHub's registry (ghcr.io) signs each link for only 5 to 10 minutes, and a multi-GB layer did not arrive inside one on any machine tried. Docker Hub's links last 50 minutes. Two ways:
   - **A public PyTorch image, as the last run did.** `vastai/pytorch` (Docker Hub, often already on Vast's machines), named by digest. `start` installs the server's pinned libraries and runs [../text-to-image-server/server.py](../text-to-image-server/server.py), which travels inside the command itself. Print it with:

     ```sh
     python start_line.py > start.json      # paste its list as the build's `start`
     ```

   - **An image of your own**, built from [../text-to-image-server](../text-to-image-server) and pushed to Docker Hub (or any registry with long-lived links). It carries no weights, so it may be public. If private, give the pool a pull-only login (console: Models → Add a trained model → Container → Private registries, or `PUT /pool/containers/registry-logins`); the pool hands it only to the provider's create call (D183).

2. **Give the pool the hub's read-only token.** FLUX.1-schnell is gated: accept its terms on the hub. Then save a read token: on the console, *Models → Model hub tokens → Read-only token → Type in*, then *Test and save*; or
   `PUT /pool/models/hub-credential` with `{"read_token": ...}`. A token that can write is refused.

   The pool places it only on a machine whose agent fetches from the hub (D184, D208), as an owner-only file for the agent.

3. **The pool's SSH key, for RunPod.** RunPod puts no account keys on a pod: the pool must put its own there, from `rented.ssh_key` (the private key it signs in with; its `.pub` beside it). Without it every pod refuses the pool. Vast adds the account's keys itself. On the console: *Providers → The pool's SSH key*, the path, then *Save key path*.

4. **The pool's file**, through `gpm config apply`. Turn containers on first, with `PATCH /pool/containers`.

   ```yaml
   catalog:
     flux-schnell:
       variants:
         - tag: "vastai/pytorch@sha256:1919f712aff6e2d18c21cf05f0e3d425b836d3eb9f37048d9601b21564125730"  # cuda-12.6.3-auto
           engine: container
           port: 8080
           needs: { card: true }
           start: [...]                # the list start_line.py prints
           weights:
             hub: black-forest-labs/FLUX.1-schnell
             include: [model_index.json, "scheduler/*", "text_encoder/*", "text_encoder_2/*",
                       "tokenizer/*", "tokenizer_2/*", "transformer/*", "vae/*"]
           # No size_gb: the pool reads it as weights to fit on the card, with a tenth and a cache
           # reserve, within 90% (33.7 GB, the hub's listing for these patterns, asks for 45 GB;
           # the last run logged 29.2 GB fetched); here the card is chosen by
           # min_gpu_memory_gb below, so 40 GB cards qualify. In a pool of several profiles, where
           # the offer policy is shared, size_gb sizes this profile alone (docs/several-engines.md).
   rented:
     ssh_key: ~/.ssh/id_ed25519    # see 3
     engine: container             # or a profile beside other engines' (docs/several-engines.md)
     models: [flux-schnell]        # a container build alone
     offer_policy: { min_gpu_memory_gb: 40, min_disk_gb: 100, max_all_in_hourly: 0.80 }
   ```

   **Card:** 40 GB or more holds FLUX.1-schnell's weights (about 34 GB) with room to make a picture. A smaller card would have to move its weights between the card and memory for every picture.

   **Disk:** holds the image and the weights.

   **Download speed:** the pool judges each offer by the speed it has measured, not the speed advertised (D208). It gives up a machine whose download falls under `rented.teardown.min_pull_mbps`, and one whose image download keeps retrying (D209).

   **Time limits:** the image download must fit in `rented.teardown.max_starting_minutes` (default 10), and the weights download plus the load in `max_preparing_minutes` (default 30).

## Last run

**2026-11-28, gpm-server 0.60.0 (D208, D209): 5 passed, 0 failed, $0.097.**
- **Machine:** RunPod Secure Cloud, 1x A40 48 GB, on demand at $0.604/h.
- **Ready 9.3 minutes after renting:**
  - the 9.7 GB `vastai/pytorch` image from Docker Hub, in about 4 minutes;
  - the agent installed in place;
  - 29.2 GB of weights from the hub at 1,370 Mbps (measured; advertised 1,000);
  - the server's libraries installed and FLUX loaded.
- **A 1024x1024 picture in 4 steps:** 4.3 s to make, 6.0 s through the router.
- **Two at once:** answered one after the other.

The earlier tries, each a finding (D208, D209):

| Try | What happened | What it taught |
|---|---|---|
| Weights baked into a 38 GB image on ghcr.io, five Vast rentals (2026-11-26) | Never started: every multi-GB layer "Retrying" for up to an hour | ghcr.io's links expire in 5 to 10 minutes; the machines downloaded far below their advertised speed (20 Mbps against 561) |
| A 4 GB server image on ghcr.io, Vast | Its 3.8 GB PyTorch layer retried the same way | No image layer larger than a few minutes of download may come from ghcr.io |
| `vastai/pytorch` on Vast | Downloaded without a retry, then did not start for 15 minutes; given up | A marketplace machine's figures are its host's own word |
| `vastai/pytorch` on RunPod, without `rented.ssh_key` | Image in 4.5 minutes; every SSH attempt refused | RunPod adds no account keys; the pool must place its own (check 10 failed the same way) |
