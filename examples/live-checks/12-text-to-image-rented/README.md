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

## Last run

_Filled in from the live check before the release._
