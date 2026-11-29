"""The console's serving plan builder, driven in a headless browser (S19 stage 7, D204).

    python check.py --model gemma4:31b --local-model gemma-4-e4b

What it checks: New workload… opens the builder; the toggles write a plan; the JSON tab edits the
same plan both ways; the Code tab writes the SDK, command-line and HTTP versions; Plan reads it back
against the live market (it never presses Create); Change serving plan… on a running workload shows
current and proposed, and saves. Screenshots go to ./shots.

Runs from a checkout of the repository (it uses the tests' browser helper) with Chrome or Chromium
installed. Give it a temporary admin key — `gpm key create --role admin --label console-check`, then
`gpm key revoke` — since it is typed into the console's sign-in form. Spends nothing: the one
workload it creates, for the change step, runs on reserved workers of the operator's machines.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "tests")]
from fakes.browser import a_browser, open_page  # noqa: E402
from live import CONTROL, Checks, admin_key, control, fresh, ok_json, run, wait_until  # noqa: E402
from test_console_serving_plan import MORE  # noqa: E402  (page helpers: __toggle, __tab, __json, __setJson)
from test_console_workloads import HELPERS  # noqa: E402  (page helpers: __set, __click, __text, __confirm)

SHOTS = HERE / "shots"


def shot(page, name: str, height: int = 1400) -> None:
    SHOTS.mkdir(exist_ok=True)
    page.call("Emulation.setDeviceMetricsOverride", width=1280, height=height, deviceScaleFactor=1, mobile=False)
    data = page.call("Page.captureScreenshot", format="png", captureBeyondViewport=True)["data"]
    (SHOTS / f"{name}.png").write_bytes(base64.b64decode(data))


def signed_in(page) -> None:
    page.until("(document.getElementById('key-dialog') || {}).open === true", within=60, what="the page")
    page.js(f"document.getElementById('key-input').value = {json.dumps(admin_key())};"
            "document.getElementById('key-form').requestSubmit(); true")
    page.js(HELPERS)
    page.js(MORE)
    page.until("__text().includes('New workload')", within=30, what="the workloads screen")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="gemma4:31b", help="a model the pool can rent: planned, never created")
    parser.add_argument("--local-model", default="gemma-4-e4b", help="a chat model on a local host, for the change step")
    args = parser.parse_args()
    if a_browser() is None:
        raise SystemExit("no Chrome or Chromium found")
    c = Checks("the console's plan builder")
    name = fresh("live-console")
    plan = {"until_ready": ["shared", {"hosted": {"budget": {"per_day": 0.5}}}],
            "substitute": [{"model": args.local_model, "after_s": 20}], "max_min": 30}
    ok_json(control("POST", "/pool/workloads", {"name": name, "hours": 1, "model": args.local_model,
                                                 "latency_s": 30, "parallel": 1,
                                                 "serve": {"steady": "local", "reserve": {"local": 1}}}), 201)
    try:
        with open_page(f"{CONTROL}/ui/#workloads") as page:
            signed_in(page)
            page.js("__click('New workload…')")
            page.until("__text().includes('Serving plan')", within=30, what="the builder")
            for label, value in (("Name", "live-planned"), ("Model", args.model), ("Answers at once", "2"),
                                 ("Hours", "1"), ("Budget ($)", "1")):
                page.js(f"__set({json.dumps(label)}, {json.dumps(value)})")
            for toggle in ("Cover start-up and replacements with…", "When every worker is busy, also use…",
                           "At certain hours, keep off hosted APIs"):
                page.js(f"__toggle({json.dumps(toggle)})")
            shot(page, "1-builder")
            page.js("__tab('JSON')")
            written = page.js("__json()")
            c.note(f"the toggles wrote: {json.dumps(written)}")
            c.check("the toggles write until_ready, when_full and a time rule",
                    written.get("until_ready") and written.get("when_full") and written.get("rules"), written)

            page.js(f"__setJson({json.dumps(json.dumps(plan))})")
            page.js("__tab('Builder')")
            page.js("document.querySelector('details.advanced').open = true; true")
            shot(page, "2-builder-from-json")
            c.check("the builder reads the JSON back", page.js("__field('Stop-gap at most (min)').value") == "30")
            page.js("__tab('Code')")
            code = page.js("__text()")
            c.check("the Code tab has the SDK, the command line and HTTP",
                    "serve={" in code and "--serve - <<'EOF'" in code and "/pool/workloads" in code)
            shot(page, "3-code")

            page.js("__click('Plan')")
            page.until("__text().includes('What it will do') || !!document.querySelector('.serving-plan .error')",
                       within=120, what="the readback")
            text = page.js("__text()")
            c.check("Plan reads it back against the live market", "What it will do" in text, text[-400:])
            c.check("the substitute is read back", "Substitute" in text)
            c.check("the most it can spend is shown", "Most it can spend" in text)
            shot(page, "4-readback", height=2200)

            page.js("location.hash = '#overview'; true")
            page.js("location.hash = '#workloads'; true")
            page.until("!!document.querySelector('table.workloads') && __text().includes('Change serving plan')",
                       within=30, what="the workloads table")
            # Its own row: other workloads may be running.
            row = f"[...document.querySelectorAll('table.workloads tr')].find((r) => r.textContent.includes({json.dumps(name)}))"
            page.js(f"__click('Change serving plan…', {row})")
            page.until("document.getElementById('confirm-dialog').open", within=10, what="the change")
            body = page.js("document.getElementById('confirm-body').textContent")
            c.check("Change serving plan… shows current and proposed", "Current" in body and "Proposed" in body, body[:300])
            shot(page, "5-change")
            changed = {"steady": "local", "reserve": {"local": 1}, "defaults": {"keep_on": "any"}}
            page.js("(() => { const a = document.querySelector('#confirm-body textarea'); a.value = "
                    + json.dumps(json.dumps(changed)) + "; a.dispatchEvent(new Event('input')); return true; })()")
            page.js("__confirm('')")
            page.until("!document.getElementById('confirm-dialog').open || !!document.querySelector('#confirm-body .error')",
                       within=10, what="the dialog")
            refused = page.js("(document.querySelector('#confirm-body .error') || {}).textContent || '' ||"
                              f" ({row}.querySelector('.error') || {{}}).textContent || ''")
            c.check("the dialog accepts the change", not refused, refused)
            shot(page, "6-after-change")
        saved = wait_until(lambda: (ok_json(control("GET", f"/pool/workloads/{name}"))["workload"]["policy"]
                                    .get("serve", {}).get("defaults") == {"keep_on": "any"}), "the change saved", within=20, every=1)
        c.check("the change is saved", saved)
    finally:
        ok_json(control("POST", f"/pool/workloads/{name}/end"))
    return c.done()


if __name__ == "__main__":
    run(main)
