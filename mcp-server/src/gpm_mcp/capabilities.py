"""What the key can have done, and which of the pool's models does it (docs/spec/mcp-server.md §3, §8).

The person and the agent's model see capabilities — ask, draw, transcribe — never a model's name
(D352). The pool says, in `GET /pool/status`, the operator's best model for each
operation and language (`models[name].best_for`, D350, D351) — of an ordered list, the one that
is the answer now, its first ready model (DPH-BEST); this module reads it, picks the model for a call
by its operation and its language, and keeps every name it knows so that none is said back.
The server reads the status again before each call, so a list's answer is the one of the moment.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any, Mapping, Optional

from .files import Refused

DEFAULT = "default"


@dataclasses.dataclass(frozen=True)
class Operation:
    """One tool's operation: the kind of request the pool serves it as, and its words."""

    tool: str
    kind: str
    #: As a capability is named to the person: "drawing or editing a picture".
    doing: str
    #: What its input is called, in a refusal for its language: "prompt", "recording".
    input: str


OPERATIONS = {
    "ask": Operation("ask", "chat", "asking a question", "request"),
    "draw_picture": Operation("draw_picture", "image", "drawing or editing a picture", "prompt"),
    "transcribe": Operation("transcribe", "transcribe", "transcribing a recording", "recording"),
}

#: Names for the languages a refusal may need to say; any other is said by its code.
LANGUAGE_NAMES = {
    "ar": "Arabic", "de": "German", "el": "Greek", "en": "English", "es": "Spanish", "fa": "Persian",
    "fr": "French", "he": "Hebrew", "hi": "Hindi", "hy": "Armenian", "it": "Italian", "ja": "Japanese",
    "ka": "Georgian", "ko": "Korean", "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ru": "Russian",
    "th": "Thai", "tr": "Turkish", "uk": "Ukrainian", "yi": "Yiddish", "zh": "Chinese",
}

#: Letters of a script that says its language, by Unicode block: a cheap, deterministic guess at the
#: language of a text, from its script alone (D351). A script shared by many languages —
#: Latin above all — says none, and the operation's default model is used.
_SCRIPTS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("he", re.compile(r"[א-תיִ-ﭏ]")),          # Hebrew letters (Yiddish too)
    ("ar", re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")),
    ("ru", re.compile(r"[Ѐ-ӿ]")),                        # Cyrillic
    ("el", re.compile(r"[Ͱ-Ͽἀ-῿]")),           # Greek
    ("hy", re.compile(r"[԰-֏]")),                        # Armenian
    ("ka", re.compile(r"[Ⴀ-ჿ]")),                        # Georgian
    ("hi", re.compile(r"[ऀ-ॿ]")),                        # Devanagari
    ("th", re.compile(r"[฀-๿]")),                        # Thai
    ("ko", re.compile(r"[가-힯ᄀ-ᇿ㄰-㆏]")),  # Hangul
    ("ja", re.compile(r"[぀-ヿ]")),                        # Hiragana and Katakana
    ("zh", re.compile(r"[一-鿿]")),                        # Han
)
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")


def language_named(code: str) -> str:
    name = LANGUAGE_NAMES.get(code)
    return f"{name} ({code})" if name else code


def language_of(text: Optional[str]) -> Optional[str]:
    """The language a text's script says, or None: the script with the most letters in it, where
    that is one of `_SCRIPTS`'s. Japanese is said where kana are found among Han letters."""
    if not text:
        return None
    counts = {code: len(pattern.findall(text)) for code, pattern in _SCRIPTS}
    if counts["ja"] and counts["zh"]:
        counts["ja"] += counts.pop("zh")
    code, most = max(counts.items(), key=lambda item: item[1])
    if most == 0 or len(_LATIN.findall(text)) > most:
        return None
    return code


@dataclasses.dataclass(frozen=True)
class Choice:
    """The model a call is sent to, never said: its name, and what it takes."""

    model: str
    language: Optional[str]
    inputs: frozenset[str]
    #: The languages its input is in, where the pool says; None: any.
    takes: Optional[frozenset[str]]


class PoolView:
    """What `GET /pool/status` says of the key's models and its best per operation."""

    def __init__(self, status: Mapping[str, Any]):
        models = status.get("models") if isinstance(status.get("models"), dict) else {}
        self.models: dict[str, dict[str, Any]] = {n: m for n, m in models.items() if isinstance(m, dict)}
        #: {kind: {language or "default": model}}, from each model's `best_for`. An operation chosen
        #: by what a job starts from (`{video: {input: [language, …]}}`, DPH-BEST) is no tool's here:
        #: no tool of this server makes a clip, so it is not read, and never read as by language.
        self.best: dict[str, dict[str, str]] = {}
        for name, model in self.models.items():
            best_for = model.get("best_for") if isinstance(model.get("best_for"), dict) else {}
            for kind, languages in best_for.items():
                for language in languages if isinstance(languages, list) else ():
                    if isinstance(language, str):
                        self.best.setdefault(kind, {})[language] = name
        listed = status.get("model_set") if isinstance(status.get("model_set"), list) else []
        #: Every name the pool said, to be kept out of what the server says.
        self.names = frozenset(n for n in [*self.models, *listed] if isinstance(n, str) and n)
        #: Whether the pool says what each model does at all (an older one does not).
        self.says_models = isinstance(status.get("models"), dict)

    def offers(self, tool: str) -> bool:
        return OPERATIONS[tool].kind in self.best

    def entry(self, kind: str) -> dict[str, str]:
        return self.best.get(kind, {})

    def traits(self, model: str) -> tuple[frozenset[str], Optional[frozenset[str]], bool]:
        said = self.models.get(model, {})
        inputs = frozenset(i for i in said.get("inputs") or () if isinstance(i, str))
        languages = said.get("languages")
        takes = frozenset(languages) if isinstance(languages, list) else None
        return inputs, takes, said.get("ready") is True

    def choose(self, tool: str, language: Optional[str]) -> Choice:
        """The model for this call: the best for its operation in its language, else the
        operation's default. Refused, with nothing sent and no model named, where there is
        neither, or where the model takes its input in other languages."""
        operation = OPERATIONS[tool]
        entry = self.entry(operation.kind)
        model = entry.get(language) if language else None
        if model is None:
            model = entry.get(DEFAULT)
        if model is None:
            own = ", ".join(language_named(code) for code in sorted(entry)) or "none"
            if language:
                raise Refused("no_model_for_language",
                              f"this pool has no model chosen for {operation.doing} in {language_named(language)}, "
                              f"and none for every language: only for {own}",
                              f"Nothing was sent to the pool. Send the {operation.input} in one of those languages "
                              f"(with `language`), or tell the person to ask the pool's operator to choose a model "
                              f"for {operation.doing} in {language_named(language)}.")
            raise Refused("language_needed",
                          f"this pool chose a model for {operation.doing} only for some languages ({own}), and "
                          f"the {operation.input}'s language is not known",
                          "Nothing was sent to the pool. Call again with `language`, an ISO 639-1 code.")
        inputs, takes, _ready = self.traits(model)
        if language and takes is not None and language not in takes:
            wanted = " or ".join(language_named(code) for code in sorted(takes))
            raise Refused("write_in_another_language",
                          f"{operation.doing} here takes a {operation.input} in {wanted} only, and this one is in "
                          f"{language_named(language)}",
                          f"Nothing was sent to the pool. Write the {operation.input} in {wanted} and call again, "
                          f"with `language` set to match." if operation.input != "recording" else
                          f"Nothing was sent to the pool. A recording in {wanted} can be transcribed here.")
        return Choice(model=model, language=language, inputs=inputs, takes=takes)

    def capabilities(self, offered: frozenset[str]) -> list[dict[str, Any]]:
        """What the key can have done, by capability: its tool, the languages with a model of
        their own, whether one serves every other language, the languages its input must be in
        (the default model's), whether it is ready now — and whether this server offers its tool."""
        found: list[dict[str, Any]] = []

        def add(name: str, tool: str, entry: dict[str, str]) -> None:
            if not entry:
                return
            default = entry.get(DEFAULT)
            default_takes = self.traits(default)[1] if default else None
            found.append({
                "capability": name, "tool": tool,
                "languages": sorted(code for code in entry if code != DEFAULT),
                "every_language": default is not None,
                "input_languages": sorted(default_takes) if default_takes is not None else None,
                "ready": any(self.traits(model)[2] for model in entry.values()),
                "offered": tool in offered,
            })

        add("ask a question", "ask", self.entry("chat"))
        add("ask about pictures", "ask",
            {code: model for code, model in self.entry("chat").items() if "image" in self.traits(model)[0]})
        add("draw a picture", "draw_picture", self.entry("image"))
        add("edit a picture", "draw_picture", self.entry("image"))
        add("transcribe a recording", "transcribe", self.entry("transcribe"))
        return found

    def unsaid(self, text: str) -> str:
        """`text` with every model's name the pool said, as a refusal quotes one, taken out."""
        for name in sorted(self.names, key=len, reverse=True):
            for quoted in (f"'{name}'", f'"{name}"', f"`{name}`"):
                text = text.replace(quoted, "the pool's model")
        return text
