"""How a hosted API's answers are read for money (D164, D166, D223): a refusal for what it means,
and an answer's token counts for what it costs.

Found adding Google Gemini: Google's rate limit says "quota" and "billing" in its words, which read
as "out of money" would take the host out until an operator put it back; and an API may leave
thinking tokens out of `completion_tokens` while billing them as output. Every test here reads
bytes only: no network, no provider.
"""

from __future__ import annotations

import json

from gpm_server.engines.hosted import HostedOpenAIEngine

read = HostedOpenAIEngine

GOOGLE_RATE_LIMIT = {"error": {
    "code": 429, "status": "RESOURCE_EXHAUSTED",
    "message": "You exceeded your current quota, please check your plan and billing details."}}


def body(value) -> bytes:
    return json.dumps(value).encode()


# --- refusals ---


def test_a_rate_limit_in_googles_convention_is_busy_though_its_words_say_quota_and_billing():
    assert read.refusal(429, body(GOOGLE_RATE_LIMIT)) == "busy"
    assert read.refusal(429, body([GOOGLE_RATE_LIMIT])) == "busy", "an error wrapped in a list reads the same"


def test_out_of_money_is_still_read_where_it_is_said():
    assert read.refusal(429, body({"error": {"code": "insufficient_quota", "message": "quota"}})) == "out_of_funds", \
        "a code that means out of money wins over the 429"
    assert read.refusal(402, b"{}") == "out_of_funds"
    billing = {"error": {"code": 400, "status": "FAILED_PRECONDITION", "message": "Billing is not enabled."}}
    assert read.refusal(400, body(billing)) == "out_of_funds", "only a rate limit is spared the words"
    assert read.refusal(400, body([billing])) == "out_of_funds"
    plain = {"error": {"message": "You exceeded your current quota; check your billing details."}}
    assert read.refusal(429, body(plain)) == "out_of_funds", "a 429 that is not RESOURCE_EXHAUSTED: as before"


def test_a_rate_limit_too_long_to_parse_is_still_busy_and_spares_only_its_own_words():
    long = dict(GOOGLE_RATE_LIMIT)
    long["error"] = {**GOOGLE_RATE_LIMIT["error"], "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
         "violations": [{"quotaMetric": f"metric-{n}", "quotaId": "x" * 200} for n in range(30)]}]}
    raw = body(long)
    assert len(raw) > 4096, "longer than what is parsed"
    assert read.refusal(429, raw) == "busy"
    spent = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                       "message": "Your prepaid credit balance is depleted; check your billing details."}}
    assert read.refusal(429, body(spent)) == "out_of_funds", \
        "a 429 of that status that speaks of a credit balance is out of money still"


def test_other_refusals_are_unchanged():
    assert read.refusal(503, body({"error": {"message": "overloaded"}})) == "busy"
    assert read.refusal(400, body({"error": {"message": "unknown model"}})) == "request"
    assert read.refusal(400, body(["not an error"])) == "request"


# --- token counts ---


def test_output_is_never_counted_under_what_the_total_says():
    thinking = {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 115}}
    assert read.counts(body(thinking)) == (10, 0, 105, 0), "thinking tokens left out of completion are counted"
    plain = {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
    assert read.counts(body(plain)) == (10, 0, 5, 0)
    short = {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 12}}
    assert read.counts(body(short)) == (10, 0, 5, 0), "a total under the parts never lowers the output"
    for odd in (True, "115", None):
        usage = {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": odd}}
        assert read.counts(body(usage)) == (10, 0, 5, 0), f"total_tokens {odd!r} is not a number"


def test_an_embedding_is_charged_as_before():
    embedding = {"usage": {"prompt_tokens": 10, "total_tokens": 12}}
    assert read.counts(body(embedding)) == (10, 0, 0, 0), "nothing generated: no output charged"


def test_a_stream_that_says_its_usage_in_every_chunk_is_counted_at_its_last():
    def chunk(prompt, completion, total):
        frame = {"choices": [{"delta": {"content": "x"}}],
                 "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}}
        return b"data: " + body(frame) + b"\n\n"
    tail = chunk(10, 1, 11) + chunk(10, 2, 52) + chunk(10, 3, 93) + b"data: [DONE]\n\n"
    assert read.counts(tail) == (10, 0, 83, 0)


# --- a rate limit of nothing (the D223 follow-up) ---

NO_QUOTA = {"error": {
    "code": 429, "status": "RESOURCE_EXHAUSTED",
    "message": ("You exceeded your current quota, please check your plan and billing details. Quota exceeded for "
                "metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0, "
                "model: gemini-3-pro-image")}}


def test_a_rate_limit_whose_limit_is_nothing_is_never_waited_for():
    assert read.refusal(429, body(NO_QUOTA)) == "no_quota"
    assert read.refusal(429, body([NO_QUOTA])) == "no_quota", "list-wrapped as well"
    failure = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Resource has been exhausted.",
                         "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                             {"quotaMetric": "m", "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
                              "quotaValue": "0"}]}]}}
    assert read.refusal(429, body(failure)) == "no_quota"
    spent = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "insufficient credit; limit: 0"}}
    assert read.refusal(429, body(spent)) == "out_of_funds", "out of money still means that first"


def test_a_rate_limit_with_a_quota_is_still_busy():
    some = json.loads(json.dumps(NO_QUOTA))
    some["error"]["message"] = some["error"]["message"].replace("limit: 0,", "limit: 10,")
    assert read.refusal(429, body(some)) == "busy"
    failure = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Resource has been exhausted.",
                         "details": [{"@type": "type.googleapis.com/google.rpc.QuotaFailure",
                                      "violations": [{"quotaMetric": "m", "quotaValue": "15"}]}]}}
    assert read.refusal(429, body(failure)) == "busy"
    for words in ("limit: 0.5 per second", "limit: 0,5", "ratelimit: 0 remaining", "limit: 0x10"):
        assert read.refusal(429, body({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                                 "message": words}})) == "busy", words


def test_a_providers_own_words_are_read_for_the_app():
    from gpm_server.engines.hosted import said

    assert said(body(NO_QUOTA)).startswith("You exceeded your current quota")
    assert said(body([NO_QUOTA])).startswith("You exceeded")
    assert said(b"<html>bad gateway at 203.0.113.9</html>") == "", "a proxy's page is never passed on"
    assert len(said(body({"error": {"message": "x" * 5000}}))) == 500
    long = body({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded\nfor metric",
                           "details": [{"pad": "x" * 70000}]}})
    assert said(long) == "Quota exceeded\nfor metric", "found in the raw bytes, escapes read"
