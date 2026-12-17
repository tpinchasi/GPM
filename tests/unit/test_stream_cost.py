"""What a streamed chat answer cost, said in its last chunk (DSTREAM-COST): the router's frame
filter alone — frames that say more pass at once, the closing ones are held only to the stream's
end, and the one key is added to the last chunk before `[DONE]` without touching any other byte."""

from __future__ import annotations

import json

from gpm_server.router.app import _CostAtTheEnd


def chunk(content=None, finish=None, choices=True, **more):
    body = {"id": "c", "object": "chat.completion.chunk", **more}
    body["choices"] = [{"index": 0, "delta": {"content": content} if content else {}, "finish_reason": finish}] \
        if choices else []
    return f"data: {json.dumps(body)}\n\n".encode()


DONE = b"data: [DONE]\n\n"


def test_words_pass_at_once_and_the_end_is_held_until_the_stream_ends():
    costed = _CostAtTheEnd()
    assert costed.feed(chunk("hello")) == chunk("hello")
    assert costed.feed(chunk(finish="stop")) == b"", "the chunk that ends its choice waits for the cost"
    assert costed.feed(DONE) == b""
    out = costed.finish(0.0000012345678)
    frames = out.split(b"\n\n")
    last = json.loads(frames[0][6:])
    assert last["gpm"] == {"cost_usd": 0.000001235} and last["choices"][0]["finish_reason"] == "stop"
    assert out.endswith(DONE)


def test_the_cost_goes_on_the_usage_chunk_where_one_is_sent():
    costed = _CostAtTheEnd()
    sent = chunk("hi") + chunk(finish="stop") + chunk(choices=False, usage={"total_tokens": 3}) + DONE
    out = b"".join(costed.feed(sent[i:i + 7]) for i in range(0, len(sent), 7)) + costed.finish(0.5)
    frames = [json.loads(f[6:]) for f in out.split(b"\n\n") if f.startswith(b"data: {")]
    assert ["gpm" in f for f in frames] == [False, False, True] and frames[-1]["usage"] == {"total_tokens": 3}
    untouched = chunk("hi") + chunk(finish="stop")
    assert out.startswith(untouched), "every frame before it as it came"


def test_a_choice_that_ends_while_another_goes_on_is_passed_on_when_it_does():
    costed = _CostAtTheEnd()
    assert costed.feed(chunk(finish="stop")) == b""
    assert costed.feed(chunk("more")) == chunk(finish="stop") + chunk("more"), "in order, nothing kept back"
    assert costed.feed(b": keep-alive\n\n") == b": keep-alive\n\n"
    assert costed.feed(chunk(finish="length") + b": ping\n\n" + DONE) == b""
    out = costed.finish(1.0)
    assert out.split(b"\n\n")[1] == b": ping" and out.endswith(DONE), "a comment among the held keeps its place"
    assert json.loads(out.split(b"\n\n")[0][6:])["gpm"] == {"cost_usd": 1.0}


def test_crlf_frames_are_read_and_written_back_as_they_came():
    costed = _CostAtTheEnd()
    word = chunk("x").replace(b"\n\n", b"\r\n\r\n")
    assert costed.feed(word) == word, "passed at once, not held for want of a blank line it knows"
    costed.feed(chunk(finish="stop").replace(b"\n\n", b"\r\n\r\n") + b"data: [DONE]\r\n\r\n")
    out = costed.finish(0.25)
    assert out.endswith(b"data: [DONE]\r\n\r\n") and b'"gpm":{"cost_usd":0.25}' in out


def test_no_cost_known_leaves_the_end_as_it_came_and_an_error_is_never_held():
    costed = _CostAtTheEnd()
    sent = chunk("a") + chunk(finish="stop") + DONE
    assert costed.feed(sent) + costed.finish(None) == sent
    costed = _CostAtTheEnd()
    error = b'data: {"error": {"message": "overloaded"}}\n\n'
    assert costed.feed(error) == error
    assert costed.finish(0.1) == b"", "nothing to say it on: nothing is made up"


def test_a_stream_with_no_chunk_to_say_it_on_gets_none_added():
    costed = _CostAtTheEnd()
    assert costed.feed(chunk("a")) == chunk("a")
    assert costed.feed(DONE) == b""
    assert costed.finish(0.3) == DONE, "no new chunk is ever made: a client reading choices[0] would trip on one"


def test_a_chunk_that_already_names_gpm_has_it_replaced():
    costed = _CostAtTheEnd()
    costed.feed(chunk(finish="stop", gpm={"cost_usd": 99}))
    out = costed.finish(0.2)
    assert json.loads(out[6:].split(b"\n\n")[0])["gpm"] == {"cost_usd": 0.2}


def test_the_sdk_reads_the_cost_as_its_chunk_passes_however_the_bytes_are_split():
    import httpx
    from gpm_client.transport import STREAM_COST, _StreamInterruptWrapper, stream_cost

    sent = chunk("hi") + chunk(finish="stop", gpm={"cost_usd": 0.25}) + DONE
    for size in (1, 5, 64, len(sent)):
        response = httpx.Response(200, headers={"content-type": "text/event-stream; charset=utf-8"})
        wrapper = _StreamInterruptWrapper([sent[i:i + size] for i in range(0, len(sent), size)], response)
        for _ in wrapper:
            if STREAM_COST in response.extensions:
                break  # known before the stream is read to its end
        assert stream_cost(response) == 0.25, size
    plain = httpx.Response(200, headers={"content-type": "application/json"})
    assert list(_StreamInterruptWrapper([sent], plain)) == [sent] and stream_cost(plain) is None, \
        "only an event stream is read"
    told = httpx.Response(200, headers={"content-type": "text/event-stream"})
    list(_StreamInterruptWrapper([chunk("x", gpm={"cost_usd": "free"}) + DONE], told))
    assert stream_cost(told) is None, "a figure that is not a number is no cost"
