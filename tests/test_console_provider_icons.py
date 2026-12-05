"""The providers' marks on the console (D276): carried with the page, keyed by what names each
provider, readable on both surfaces, and never loaded from another site."""

from __future__ import annotations

import json
import re
from importlib.metadata import entry_points
from pathlib import Path

from gpm_server.hosted_presets import PRESETS

STATIC = Path(__file__).resolve().parents[1] / "server/src/gpm_server/console/static"
LIGHT_SURFACE, DARK_SURFACE = "#ffffff", "#171b21"  # --panel in console.css, light and dark


def _marks() -> dict:
    """provider-icons.js's table, read as data: its object written as JSON."""
    text = (STATIC / "provider-icons.js").read_text()
    data = text[text.index("const PROVIDER_ICONS = ") + len("const PROVIDER_ICONS = "):].rstrip().removesuffix(";")
    data = data.replace("Object.freeze(", "").replace("})", "}")
    data = re.sub(r"\b(rented|hosted|box|evenodd|paths):", r'"\1":', data)
    data = re.sub(r",(\s*[\]}])", r"\1", data)
    return json.loads(data)


def _contrast(a: str, b: str) -> float:
    def luminance(colour: str) -> float:
        channels = [int(colour.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_each_mark_is_keyed_by_a_provider_the_console_can_show():
    """A mark under a name nothing has would never be drawn, and a renamed plug-in or preset
    would silently lose its mark — so every key must be a built-in plug-in's type or a preset's id."""
    marks = _marks()
    assert set(marks) == {"rented", "hosted"}
    built_in = {e.name for e in entry_points(group="gpm.providers") if e.value.startswith("gpm_server.")}
    assert set(marks["rented"]) <= built_in, set(marks["rented"]) - built_in
    assert set(marks["hosted"]) <= {p.id for p in PRESETS}, set(marks["hosted"]) - {p.id for p in PRESETS}
    # The test double, and the presets that are any provider of a format, have none of their own.
    assert "fake" not in marks["rented"]
    assert not {"openai-compatible", "anthropic-compatible"} & set(marks["hosted"])


def test_each_mark_is_paths_and_colours_only():
    """Drawn into the page as SVG elements: a viewBox and path data, filled with the text's colour
    or a colour — nothing that could name another site or run."""
    for group, table in _marks().items():
        for key, mark in table.items():
            assert re.fullmatch(r"-?[\d.]+ -?[\d.]+ [\d.]+ [\d.]+", mark["box"]), (group, key)
            assert set(mark) <= {"box", "evenodd", "paths"} and mark["paths"], (group, key)
            for fill, d in mark["paths"]:
                assert re.fullmatch(r"[MmLlHhVvCcSsQqTtAaZz\d\s.,\-e]+", d), (group, key)
                colours = fill if isinstance(fill, list) else [fill]
                assert len(colours) in (1, 2), (group, key)
                for colour in colours:
                    assert colour == "currentColor" or re.fullmatch(r"#[0-9a-fA-F]{6}", colour), (group, key, colour)


def test_each_mark_reads_on_the_light_and_the_dark_surface():
    """One colour must stand out 3:1 from both surfaces (non-text contrast); a [light, dark] pair
    each from its own. A mark kept in its several brand colours must have most of them read."""
    for group, table in _marks().items():
        for key, mark in table.items():
            for surface, side in ((LIGHT_SURFACE, 0), (DARK_SURFACE, 1)):
                fills = [f[side] if isinstance(f, list) else f for f, _ in mark["paths"]]
                fixed = [f for f in fills if f != "currentColor"]
                reads = [f for f in fixed if _contrast(f, surface) >= 3]
                if len(set(fixed)) >= 3:
                    assert len(reads) > len(fixed) / 2, (group, key, surface)
                else:
                    assert reads == fixed, (group, key, surface, set(fixed) - set(reads))


def test_nothing_on_the_page_loads_a_providers_logo_from_another_site():
    """D276 supersedes D134's `icon_url`: the console works offline and asks no other site for a
    logo. The marks' data names no address (their sources are in the comment above them)."""
    text = (STATIC / "provider-icons.js").read_text()
    data = text[text.index("const PROVIDER_ICONS"):]
    assert "http" not in data and "url(" not in data and "<" not in data
    script = (STATIC / "app.js").read_text()
    assert "icon_url" not in script
    # A plug-in's own icon is still drawn as an image of its own SVG, never fetched.
    icon = script[script.index("function providerIcon"):script.index("const providerLabel")]
    assert "data:image/svg+xml" in icon and "https" not in icon


def test_the_page_loads_the_marks_before_the_script_that_draws_them():
    page = (STATIC / "index.html").read_text()
    assert page.index('<script src="provider-icons.js"></script>') < page.index('<script src="app.js"></script>')
    script = (STATIC / "app.js").read_text()
    # ...and draws a lettermark for every provider should the file be missing.
    assert 'typeof PROVIDER_ICONS === "undefined"' in script


def test_each_provider_is_named_beside_its_icon_in_providers_and_add_provider():
    """Every place the screen or a dialog names a provider draws its icon beside the name, and the
    icon is hidden from a screen reader: the name is the text."""
    script = (STATIC / "app.js").read_text()
    icon = script[script.index("function providerIcon"):script.index("const providerLabel")]
    assert icon.count('"aria-hidden": "true"') == 3  # the plug-in's image, a mark, a lettermark
    for drawn in (
        'el("h2", { id: `provider-${p.connection}` }, providerIcon(p), p.display_name || p.type)',  # an account's card
        "providerIcon({ preset: h.preset, display_name: name }), name)",  # a hosted API's card
        'el("strong", {}, providerIcon(p), p.display_name)',  # a plug-in's choice
        'el("strong", {}, providerIcon({ preset: p.id, display_name: p.name }), p.name)',  # a preset's choice
        'dialogTitle("Add a provider — ", providerIcon(draft.plugin), draft.plugin.display_name)',  # its title
        'el("div", {}, providerIcon(draft.plugin), draft.plugin.display_name)',  # what saving adds
        "providerIcon({ preset: draft.preset.id, display_name: draft.preset.name }), draft.preset.name)",
        'el("header", { class: "provider-head" }, el("div", {}, el("strong", {}, providerIcon({ preset: p.id,',  # its key step
        'the credential for `, providerIcon(p), providerLabel(p))',  # an account's credential
        'dialogTitle("Settings for ", providerIcon(p), providerLabel(p))',  # an account's settings
        'dialogTitle("Settings for ", providerIcon({ preset: h.preset, display_name: name }), name)',  # a hosted API's
    ):
        assert drawn in script, drawn
    # The hosted dialog names its chosen preset in its title and in what saving adds.
    assert script.count("providerIcon({ preset: draft.preset.id, display_name: draft.preset.name })") == 2
    # Every icon is drawn with no size of its own: 1.25em of the text beside it.
    assert re.search(r"providerIcon\([^()]*(\([^()]*\))?[^()]*,\s*\d+\)", script) is None
    css = (STATIC / "console.css").read_text()
    assert ".provider-icon { display: inline-block; width: 1.25em; height: 1.25em;" in css
