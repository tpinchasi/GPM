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

## Setting it up on one machine

What the owner's laptop pool ran it with (macOS, Docker from Rancher Desktop). Each step is the
operator's, once:

```sh
# 1. A registry the machine's Docker can pull from — here a throwaway one on loopback; any
#    registry works, a private one with a pull-only login (see ../12-text-to-image-rented).
docker run -d --name live-registry -p 127.0.0.1:5005:5000 registry:2
# 2. The image, for a processor (it loads a tiny public pipeline unless MODEL says otherwise).
docker build -f ../text-to-image-server/Dockerfile.cpu -t 127.0.0.1:5005/gpm/text-to-image:cpu ../text-to-image-server
docker push 127.0.0.1:5005/gpm/text-to-image:cpu      # prints the digest the build names
# 3. An agent for containers on the machine; its key goes in the pool's environment.
gpm-agent -c container.json init --engine container --port 8108 --engine-url http://127.0.0.1:8191
#    Rancher Desktop's socket is not Docker's usual place: add to container.json
#    "docker_socket": "~/.rd/docker.sock", then
gpm-agent -c container.json serve
```

and in `pool.yaml`, through `gpm config apply`:

```yaml
hosts:
  - id: mac-container
    kind: local
    engine: container
    workers: 1
    transport: { type: http, base_url: "http://127.0.0.1:8191" }
    agent: { url: "http://127.0.0.1:8108", bearer_env: GPM_CONTAINER_AGENT_KEY }
```

Containers are off by default: `PATCH /pool/containers` with `{"enabled": true, "confirm": "<the
pool's name>"}`, or the console's Models screen. With them on, anyone holding the admin key can run
an image on every machine whose owner has not set `run_containers: never`.

## Last run

2026-11-25, gpm-server 0.59.0 (before D206 and D207), gpm-agent 0.22.0 (before D207), a Mac with Rancher Desktop, the tiny pipeline on the processor: 15 passed. Its first run found Test saying ok to an image named by a tag, which Add then refuses — fixed in 0.59.0. Served 38 s after it was added; a 256x256 picture in 3.3 s.
