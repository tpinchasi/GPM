"""Get the same answer again without paying for it twice — and a different one when you want one.

    python same_answer_again.py voice-note.m4a
    python same_answer_again.py --picture "a lighthouse on a cliff at dusk" --from photo.jpg

Three things the pool does for calls that name a session:

- sends a conversation's next turn to the machine that already read it (`reply.affinity`);
- where its operator keeps answers (`pool.answer_cache`), gives the same request of the session the
  answer it already gave, at no cost (`reply.cached`);
- draws a picture you asked for as `repeatable=True` from a seed worked out from your request, so
  the same request is the same picture — and `variation=1, 2, ...` is another one. (For the pool's
  own picture builds: a hosted picture API may refuse a seed.)

An answer is kept under your own app key and the session's name: no other key or session is given it.
"""

import argparse
import time
import uuid

from gpm_client import PoolClient, picture_seed


def timed(what, call):
    started = time.monotonic()
    answer = call()
    print(f"  {what}: {time.monotonic() - started:5.1f}s   cached={answer.cached}"
          f"{' (this machine)' if answer.cached_locally else ''}   host={answer.host}"
          + (f"   affinity={answer.affinity}" if answer.affinity else ""))
    return answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("recording", nargs="?", help="a recording to transcribe twice")
    parser.add_argument("--speech-model", default="whisper-large-v3-turbo")
    parser.add_argument("--picture", help="what to draw, twice and then once differently")
    parser.add_argument("--from", dest="reference", help="a picture to draw the new one from")
    parser.add_argument("--picture-model", default="flux-schnell", help="a picture build of the pool's own")
    parser.add_argument("--cache-dir", help="keep answers in this directory, on this machine, and give them again "
                                            "without asking the pool")
    args = parser.parse_args()

    # One name for this run's calls. Use one per conversation or job, and make it hard to guess
    # where your app serves several people: a session's answers are given to whoever names it
    # with your key.
    session = uuid.uuid4().hex

    # With a directory named, an answer given again comes from this machine's files (`cached_locally`);
    # without one, from the pool's own cache where its operator keeps one.
    with PoolClient(cache_dir=args.cache_dir) as pool:
        if args.recording:
            print("A recording transcribed twice in one session:")
            first = timed("first ", lambda: pool.transcribe(args.speech_model, args.recording, session_id=session))
            again = timed("again ", lambda: pool.transcribe(args.speech_model, args.recording, session_id=session))
            assert again.text == first.text
            print("  asked not to be given what was kept:")
            timed("fresh ", lambda: pool.transcribe(args.speech_model, args.recording, session_id=session, cache="off"))

        if args.picture:
            def draw(**how):
                if args.reference:
                    return pool.edit_image(args.picture_model, args.picture, [args.reference], session_id=session, **how)
                return pool.images(args.picture_model, args.picture, session_id=session, **how)

            print("A picture asked for as repeatable, twice — the same picture:")
            first = timed("first ", lambda: draw(repeatable=True))
            again = timed("again ", lambda: draw(repeatable=True))
            assert again.pictures == first.pictures or not again.cached
            print("Another picture of the same request — and it is repeatable too:")
            other = timed("other ", lambda: draw(repeatable=True, variation=1))
            print("Not asked for as repeatable — a new picture every time, never kept:")
            timed("new   ", lambda: draw())

            references = [args.reference] if args.reference else []
            print(f"  seeds: {picture_seed(args.picture, references)} and "
                  f"{picture_seed(args.picture, references, variation=1)} — worked out from the request, nothing stored")
            for name, pictures in (("same.png", first.pictures), ("other.png", other.pictures)):
                if pictures:
                    with open(name, "wb") as out:
                        out.write(pictures[0])
                    print(f"  wrote {name}")


if __name__ == "__main__":
    main()
