# A text-to-image model in a container image, run by the agent of the operator's own machine (S15, D180)

The image is ../text-to-image-server, built with Dockerfile.cpu: on a machine without a card it
loads a tiny public test pipeline (hf-internal-testing/tiny-flux-pipe). What it checks:
  1. Containers are on, the build is tested (an image by digest; a tag alone is refused) and added
     on the host given.
  2. The agent pulls the image, runs it, and the host serves once the image's /health answers.
  3. A prompt gives a PNG through `/v1/predict`, base64 in the answer; the same seed gives the same
     picture; two at once are answered one after the other; a bad input is the image's own 400.
  4. How the agent ran it (with `docker` here): not privileged, no new privileges, no capability
     added, no directory of the machine mounted, its port on loopback only, its memory limited.

Needs containers turned on (`PATCH /pool/containers` with the pool's name, or the console) and a
host on the `container` engine. Spends nothing. Pictures are written to ./out.

| | |
|---|---|
| Spends | Nothing |
| Needs | containers on, a host on the `container` engine, the image in a registry |

```sh
python check.py --image 127.0.0.1:5005/gpm/text-to-image@sha256:<digest> --host mac-container
```

Set the pool's addresses and keys first: see [the index](../README.md).

## Last run

_Filled in from the live check before the release._
