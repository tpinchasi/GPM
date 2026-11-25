"""The console's plan chat (S19 stage 8, D204): the pool's own model writes a plan from words.

    python check.py

Checks the chat works, not how good its model is: every description comes back, within the
chat's timeout, as either a plan the pool accepts (with its readback) or the model's words with
the pool's refusals — never anything else; one request at a time (`409`, naming the one in
flight); an answer is read once; a cancelled request gives its worker back; in the console, the
proposal is put in the builder with Undo. The proposals are printed for a person to judge.

Needs `console.plan_assistant.model` set to a chat model on the operator's own machines. The
console steps need Chrome or Chromium and a checkout of the repository, and a temporary admin key
(it is typed into the sign-in form). Spends nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "tests")]
from live import CONTROL, Checks, admin_key, control, ok_json, run, wait_until  # noqa: E402

ASK = "/pool/workloads/plan-assistant"


def descriptions() -> list[dict]:
    return json.loads((HERE / "descriptions.json").read_text())


def answered(request_id: str, within: float) -> dict:
    return wait_until(lambda: (lambda seen: seen if seen.get("state") == "answered" else None)(
        ok_json(control("GET", f"{ASK}/{request_id}"))), "the chat's answer", within=within, every=1)


def busy_workers(host: str) -> int:
    return next((h.get("busy", 0) for h in ok_json(control("GET", "/pool/status"))["hosts"]
                 if (h.get("host_id") or h.get("id")) == host), 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="mac-gemma", help="the host the chat's model runs on, to watch its worker")
    parser.add_argument("--no-console", action="store_true", help="skip the browser steps")
    args = parser.parse_args()
    c = Checks("the plan chat")
    status = ok_json(control("GET", "/pool/status"))
    assistant = status.get("plan_assistant")
    if not c.check("the chat is on", assistant, "set console.plan_assistant.model"):
        return c.done()
    timeout = 180

    for case in descriptions():
        started = time.monotonic()
        asked = control("POST", ASK, {"description": case["description"], **({"plan": case["plan"]} if case.get("plan") else {})})
        if not c.check(f"{case['name']}: asked", asked.status_code == 202, asked.text[:200]):
            continue
        seen = answered(asked.json()["id"], timeout)
        took = time.monotonic() - started
        if seen.get("plan") is not None:
            c.check(f"{case['name']}: a plan the pool accepts, read back ({took:.0f}s)", seen.get("readback"))
            c.note(f"asked:    {case['description']}")
            c.note(f"proposed: {json.dumps(seen['plan'])}")
        elif seen.get("words") is not None:
            c.check(f"{case['name']}: the model's words, with the pool's refusals ({took:.0f}s)", seen.get("refusals"))
            c.note(f"refused:  {'; '.join(seen['refusals'])[:300]}")
        else:
            c.check(f"{case['name']}: answered", False, seen.get("answer") or seen)
        c.check(f"{case['name']}: read once", control("GET", f"{ASK}/{asked.json()['id']}").status_code == 404)

    first = control("POST", ASK, {"description": "Cover the start with shared machines."}).json()
    second = control("POST", ASK, {"description": "Another."})
    c.check("one request at a time, naming the one in flight",
            second.status_code == 409 and second.json().get("id") == first["id"], second.text[:200])
    try:
        wait_until(lambda: busy_workers(args.host) > 0, "the chat's request on a worker", within=30, every=0.3)
        ok_json(control("DELETE", f"{ASK}/{first['id']}"))
        t0 = time.monotonic()
        wait_until(lambda: busy_workers(args.host) == 0, "its worker given back", within=30, every=0.3)
        c.check(f"a cancelled request gives its worker back ({time.monotonic() - t0:.1f}s)", True)
    except TimeoutError as late:
        c.check("a cancelled request gives its worker back", False, late)

    if not args.no_console:
        console(c, assistant["model"])
    return c.done()


def console(c: Checks, model: str) -> None:
    from fakes.browser import a_browser, open_page
    from test_console_serving_plan import MORE
    from test_console_workloads import HELPERS

    if a_browser() is None:
        c.note("no Chrome or Chromium: the console steps are skipped")
        return
    with open_page(f"{CONTROL}/ui/#workloads") as page:
        page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
        page.js(f"document.getElementById('key-input').value = {json.dumps(admin_key())};"
                "document.getElementById('key-form').requestSubmit(); true")
        page.js(HELPERS)
        page.js(MORE)
        page.until("__text().includes('Workloads')", within=30, what="the workloads screen")
        # The form sits behind New workload… while any workload is listed, and is open otherwise.
        page.js("(() => { const b = [...document.querySelectorAll('button')].find((b) => b.textContent === 'New workload…');"
                " if (b) b.click(); return true; })()")
        page.until("!!document.querySelector('.plan-chat textarea')", within=30, what="the chat box")
        c.check("the chat names its model", f"{model} on this pool writes the plan" in page.js("__text()"))
        page.js("(() => { const box = document.querySelector('.plan-chat textarea'); box.value = "
                + json.dumps("Cover the start with the shared machines, then hosted APIs up to $2 a day.")
                + "; box.dispatchEvent(new Event('input'));"
                " __click('Propose a plan', document.querySelector('.plan-chat')); return true; })()")
        page.until("__text().includes('in the builder now') || __text().includes('did not make a plan')"
                   " || __text().includes('did not answer')", within=180, what="the answer")
        text = page.js("__text()")
        c.check("the proposal is put in the builder, with Undo", "in the builder now" in text and "Undo" in text, text[-300:])
        page.js("__click('Undo', document.querySelector('.plan-chat'))")
        page.js("__tab('JSON')")
        c.check("Undo puts the builder's plan back", page.js("__json()") == {}, page.js("__json()"))


if __name__ == "__main__":
    run(main)
