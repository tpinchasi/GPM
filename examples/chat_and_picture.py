"""A chat answer and a generated picture from one pool, with one key.

The two models run on different engines: the chat model on Ollama, the picture model in a
container. The application does not know or care; it names a model and the pool sends the
request to a machine that runs it — renting one first if the pool's operator allows that.

    python chat_and_picture.py "a lighthouse on a cliff at dusk, oil painting"
    python chat_and_picture.py "a red bicycle" --chat-model gemma4:31b --picture-model flux-schnell

Needs GPM_URL and GPM_API_KEY (an app key, gpma_...). The model names are the ones in
pool-two-engines.yaml; ask your operator for your pool's. See docs/several-engines.md.
"""

import argparse
import base64
import sys
from pathlib import Path

from gpm_client import PoolClient, PoolUnavailable, RetryPolicy


def waiting(reason: str, waited_s: float, next_try_s: float) -> None:
    # A rented machine takes minutes to start; say so rather than sit silent.
    print(f"  the pool says {reason}; waited {waited_s:.0f}s, trying again in {next_try_s:.0f}s", file=sys.stderr)


def where(answer) -> str:
    queued = f", after {answer.wait_s:.1f}s in the queue" if answer.wait_s is not None else ""
    return f"{answer.served_model} on {answer.host}{queued}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("subject", help="what the picture shows")
    parser.add_argument("--chat-model", default="gemma4:31b")
    parser.add_argument("--picture-model", default="flux-schnell")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--out", default="picture.png")
    args = parser.parse_args()

    # Wait up to 30 minutes in all: long enough for a rented machine to be found and started.
    policy = RetryPolicy(max_wait_s=1800, on_wait=waiting)
    with PoolClient(retry_policy=policy) as pool:
        try:
            # 1. The chat model writes a fuller prompt from the subject.
            reply = pool.chat(args.chat_model, [
                {"role": "system", "content": "Rewrite the user's subject as one vivid sentence for an image "
                                              "generator. Answer with the sentence only."},
                {"role": "user", "content": args.subject},
            ], max_tokens=120)
            prompt = reply.content.strip() or args.subject
            print(f"prompt: {prompt}")
            print(f"  written by {where(reply)}")

            # 2. The picture model draws it. Its inputs are the ones the container build takes.
            made = pool.predict(args.picture_model, {"prompt": prompt, "steps": args.steps})
        except PoolUnavailable as e:
            # Raised at once when nothing will rent a machine for the model (`no_lease`: no lease or
            # workload covers it), or once max_wait_s has passed with one still starting.
            print(f"the pool could not serve this: {e}", file=sys.stderr)
            return 1

    Path(args.out).write_bytes(base64.b64decode(made.outputs["image"]))
    print(f"picture: {args.out} (seed {made.outputs.get('seed')})")
    print(f"  drawn by {where(made)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
