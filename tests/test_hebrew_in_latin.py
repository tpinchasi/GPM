"""Hebrew read aloud as Latin letters with stress (D275): the speech task's Hebrew step writes its
pointing — or an app's own — as Latin letters, the stressed vowel with an acute accent; what the
speech model is handed is that reading with no stress mark (D291).

Pure: no model, no PyTorch. The pointed text is written here as Phonikud's model points it (its
vowel classes, the shin and sin dots), with its third head's marks as its own package writes them:
ole (U+05AB) after the marks of the letter whose vowel is stressed, meteg (U+05BD) on a letter whose
shva is spoken.
"""

from __future__ import annotations

import unicodedata

import pytest
from gpm_agent.pytorch_server import (
    _HEBREW_WORD,
    hebrew_in_latin,
    hebrew_words,
    read_aloud,
    read_in_latin,
)

#: Ole: the letter's vowel is stressed. Meteg: the letter's shva is spoken.
S, V = "\u05ab", "\u05bd"


TABLE = [
    # the stressed vowel with an acute accent, on whichever vowel it is
    (f"סֵ{S}פֶר", "séfer"), (f"מֶ{S}לֶךְ", "mélekh"), (f"קָטָ{S}ן", "katán"), (f"חִ{S}ילּוּק", "khíluk"),
    (f"שׁוּ{S}ק", "shuk"),
    # ח, and כ ך without dagesh: kh; כ with dagesh, and ק: k
    (f"חָלָ{S}ב", "khaláv"), (f"כֶּ{S}לֶב", "kélev"), (f"לְ{V}כָ{S}ה", "lekhá"), (f"קַ{S}יִץ", "káyits"),
    # shin sh, sin s, samekh s; tsadi ts
    (f"שָׁלוֹ{S}ם", "shalóm"), (f"שָׂדֶ{S}ה", "sadé"), (f"סַבָּ{S}א", "sabá"), (f"צִפּוֹ{S}ר", "tsipór"),
    (f"אֶ{S}רֶץ", "érets"),
    # ב: v, and b with dagesh; ו a consonant: v
    (f"בַּ{S}יִת", "báyit"), (f"וִילוֹ{S}ן", "vilón"), (f"וָ{S}לֶד", "váled"),
    # פ ף: f, and p with dagesh
    (f"אֶפְשָׁ{S}ר", "efshár"), (f"פָּרָ{S}ה", "pará"), ("כַּף", "kaf"), (f"שָׁפָ{S}ן", "shafán"),
    # holam vav o, shuruk u; a vav with holam after a shva is a consonant
    (f"אוֹ{S}ר", "or"), (f"הוּ{S}א", "hu"), (f"מִצְוֹ{S}ת", "mitsvót"),
    # vocal shva e, silent shva nothing; a word's first vav under shva is "ve"
    (f"מְ{V}רַתֵּ{S}ק", "meraték"), (f"אֶתְמוֹ{S}ל", "etmól"), (f"וְשָׁלוֹ{S}ם", "veshalóm"),
    # a shva is spoken under the first of two of the same letter (not vav or yud), and as the second
    # of two after a hiriq written without a yud; not a loanword's cluster (its "i" written with a
    # yud, its "a" with patah), nor a word's last, nor a first spoken already (D286) — as the step
    # points them, unmarked
    ("מְֽעַרְבְּבִים", "mearbevím"), ("הִתְפַּלְּלוּ", "hitpalelú"), ("מַלְכְּךָ", "malkekhá"),
    ("תִּשְׁמְעִי", "tishmeí"), ("יִשְׁמְרוּ", "yishmerú"), ("שֶׁיִּכְתְּבוּ", "sheyikhtevú"), ("נִלְמְדָה", "nilmedá"),
    ("סִפְרְךָ", "sifrekhá"), ("בְּסִפְרְךָ", "bsifrekhá"), ("כְּשֶׁתִּכְתְּבִי", "kshetikhteví"),
    ("אַתְּ", "at"), ("אַנְגְּלִית", "anglít"), ("אַנְגְּלִי", "anglí"), ("סַנְדְּוִויץ", "sandvíts"),
    ("פִּינְגְּוִוין", "pingvín"), ("מִשְׁתְּ", "misht"), (f"תִּשְׁ{V}מְעִי", "tishemí"),
    # before a בגדכפ״ת with dagesh the shva closes a syllable, even before the same letter
    ("מַתְתִּי", "mattí"), ("שַׁבַּתְתִּי", "shabattí"),
    # a word's last vav, unmarked, after a letter with no vowel is "u"; after a vowel, "v" (D286)
    ("הִתְפַּלְּלו", "hitpalelú"), ("יָשְׁבו", "yashvú"), ("תִּלְמְדו", "tilmedú"), ("בָּאו", "baú"),
    ("קַו", "kav"), (f"עַכְשָׁ{S}יו", "akhsháv"), ("לָאו", "lav"), ("כְּתָבְו", "ktavv"),
    # patah genuvah at a word's end: its vowel before its consonant, never stressed
    (f"רוּ{S}חַ", "rúakh"), (f"שָׂמֵ{S}חַ", "saméakh"), (f"יָדֻ{S}עַ", "yadúa"),
    # א and ע carry only their vowel; a word's last ה is silent, with mapiq heard
    (f"עֶ{S}רֶב", "érev"), (f"אֲנִי{S}", "aní"), (f"הָיָ{S}ה", "hayá"), (f"שֶׁלָּ{S}הּ", "sheláh"),
    # yud: silent after hiriq, a diphthong after another vowel; the yud of -ָיו
    (f"שְׁנֵ{S}י", "shnei"), (f"חַ{S}י", "khai"), (f"עָלָ{S}יו", "aláv"), (f"אֵ{S}יךְ", "eikh"),
    # a yud before a vav read as a vowel is "y"; the second yud of a pair is silent inside a word,
    # and at its end a diphthong with the first's vowel (D286)
    (f"הָיוּ{S}", "hayú"), (f"עֲשׂוּיוֹ{S}ת", "asuyót"), (f"עִנְיָ{S}ין", "inyán"), (f"חַיָּ{S}יב", "khayáv"),
    (f"חַיַּ{S}י", "khayái"),
    # a segol's yud before the endings -ךָ, -הָ, -הֶם is silent; a tsere's is still "ei" (D286)
    (f"עָלֶ{S}יךָ", "alékha"), (f"עָלֶ{S}יהָ", "aléha"), (f"אֲלֵיהֶ{S}ם", "aleihém"), (f"אֵלֶ{S}יהֶם", "eléhem"),
    (f"אֵלֶ{S}יהֶן", "eléhen"), (f"הֶיכָ{S}ן", "heikhán"), (f"סֶ{S}יפְטִי", "séifti"),
    # qamats qatan o, and qamats before hataf qamats
    (f"לְ{V}כׇ{S}ל", "lekhól"), (f"צָהֳרַ{S}יִם", "tsohoráyim"),
    # two vavs: one consonant; a geresh: j, zh, ch
    (f"תִּקְוָ{S}וה", "tikvá"), (f"גִ׳ירָפָ{S}ה", "jirafá"), (f"ז׳ַקֶ{S}ט", "zhakét"), (f"צִ'יפְּ{S}ס", "chips"), (f"צ'ִיפְּ{S}ס", "chips"),
    # one syllable: no mark, wherever ole is
    (f"מִ{S}י", "mi"), (f"כֵּ{S}ן", "ken"), (f"לֹ{S}א", "lo"),
]


@pytest.mark.parametrize(("pointed", "latin"), TABLE)
def test_each_rule_of_the_table(pointed, latin):
    assert hebrew_in_latin(f"x {pointed}", True) == f"x {latin}"


def test_two_sentences_measured_through_the_pool_come_out_as_the_careful_romanization_read_back_word_for_word():
    """The live check (D275): these two, romanized with stress marks and "kh", were transcribed back
    word for word; pointed Hebrew came back garbled. Pointed here as Phonikud points them."""
    first = (f"הַסֵּ{S}פֶר שֶׁקָּרָ{S}אתִי אֶתְמוֹ{S}ל הָיָ{S}ה מְ{V}רַתֵּ{S}ק, וַאֲנִי{S} מַמְלִ{S}יץ עָלָ{S}יו "
             f"לְ{V}כׇ{S}ל מִ{S}י שֶׁאוֹהֵ{S}ב הִיסְטוֹ{S}רְיָה.")
    assert hebrew_in_latin(first, True) == ("Haséfer shekaráti etmól hayá meraték, vaaní mamlíts aláv lekhól mi "
                                            "sheohév histórya.")
    second = f"אֶפְשָׁ{S}ר לִקְנוֹ{S}ת שְׁנֵ{S}י הַמְבּוּרְגֶּ{S}רִים לְ{V}מָחָ{S}ר?"
    # "shnéi" in the careful one; a word of one syllable is not marked
    assert hebrew_in_latin(second, True) == "Efshár liknót shnei hamburgérim lemakhár?"


def test_the_stress_is_the_heads_where_it_marks_one():
    """Ole on a syllable that is not the last: that one, not the fallback."""
    assert hebrew_in_latin(f"שֶׁ{S}לֶג", True) == "Shéleg"
    assert hebrew_in_latin("שֶׁלֶג", True) == "Shelég", "no mark: the last syllable"
    assert hebrew_in_latin(f"יַלְדָּ{S}ה יַ{S}לְדָּה", True) == "Yaldá yálda", \
        "the same letters, the stress where the head put it"


def test_where_the_head_marks_a_letter_with_no_vowel_of_its_own_the_stress_goes_to_the_next_or_the_one_before():
    assert hebrew_in_latin(f"שְׁל{S}וֹמְךָ", True) == "Shlómkha", "on the lamed: the vav's holam after it"
    assert hebrew_in_latin(f"שָׁלוֹם{S}", True) == "Shalóm", "on the last letter, silent: the vowel before"
    assert hebrew_in_latin(f"רוּחַ{S}", True) == "Rúakh", "never on a patah genuvah"
    assert hebrew_in_latin(f"מְ{V}{S}רַתֵּק", True) == "Merátek", "never on a spoken shva: the next vowel"


def test_with_no_stress_marked_the_last_syllable_is_stressed():
    assert hebrew_in_latin("מָחָר יְלָדִים", True) == "Makhár yladím"
    assert hebrew_in_latin("רוּחַ שָׁלוֹם מִי", True) == "Rúakh shalóm mi"


def test_hebrew_among_latin_words_and_digits_leaves_them_as_they_were():
    text = f"Hello, אֲנִי{S} אוֹהֵ{S}ב Python 3.14 וְגַ{S}ם GPM!"
    assert hebrew_in_latin(text, True) == "Hello, aní ohév Python 3.14 vegám GPM!"
    assert hebrew_in_latin("Hi. שָׁלוֹם", True) == "Hi. Shalóm", "a capital where a sentence begins"
    assert hebrew_in_latin("2 שָׁלוֹם (שָׁלוֹם)", True) == "2 shalóm (shalóm)"


def test_hebrew_punctuation_comes_out_latin_and_spaces_stay():
    assert hebrew_in_latin(f"בֵּית־סֵ{S}פֶר גָּדוֹל׃  כֵּן", True) == "Beit-séfer gadól.  Ken"
    assert hebrew_in_latin("שָׁלוֹם׀ עוֹלָם", True) == "Shalóm, olám", "paseq a comma"


def test_an_apostrophe_after_a_letter_a_geresh_changes_is_a_closing_quote_inside_a_quotation():
    """A geresh may end a word (סַנְדְּוִויץ'), but inside a quotation an apostrophe opened, a word's
    last apostrophe closes it and leaves the letter as it is."""
    assert hebrew_in_latin("'אֶרֶץ'", True) == "'Eréts'"
    assert hebrew_in_latin("אָמְרָה 'בַּת' לוֹ", True) == "Amrá 'bat' lo"
    assert hebrew_in_latin("'גַּג' וְסַנְדְּוִויץ'", True) == "'Gag' vesandvích"


def test_a_word_that_says_nothing_aloud_is_said_as_nothing_not_as_hebrew():
    assert hebrew_in_latin("ה שָׁלוֹם", True) == " Shalóm"


def test_text_an_app_pointed_is_read_from_its_marks_with_phonikuds_rules_for_what_it_did_not_mark():
    """No head: a word's first shva is spoken under ל מ נ ר י or before a guttural (Phonikud's own
    rule), any other shva is silent unless the app wrote meteg; the stress is the app's ole, else
    the last syllable. A word it left unpointed is left as written."""
    assert hebrew_in_latin("לְמָחָר מְרַתֵּק שְׁנֵי בְּדִיקָה", False) == "Lemakhár meraték shnei bdiká"
    assert hebrew_in_latin("שְׁאֵלָה", False) == "Sheelá", "before a guttural"
    assert hebrew_in_latin(f"בְּ{V}דִיקָה", False) == "Bediká", "the app's own meteg"
    assert hebrew_in_latin(f"עֶ{S}רֶב טוֹב", False) == "Érev tov"
    assert hebrew_in_latin("שָׁלוֹם עולם", False) == "Shalóm עולם"
    assert hebrew_in_latin("לְמָחָר", True) == "Lmakhár", "the step's own text: only its meteg says a shva is spoken"


# --- a word the app pointed among words it did not (D279) ---


def step(words):
    """A Hebrew step that points each word in `words` (its letters) as given and leaves any other
    as it is, recording each text it is handed."""
    calls = []

    def vowels(text):
        calls.append(text)
        return _HEBREW_WORD.sub(lambda m: words.get(m.group(0), m.group(0)), text)

    vowels.calls = calls
    return vowels


def test_each_word_is_read_as_whoever_pointed_it():
    """The app's לָךְ (to a woman) is kept where the step would have said לְךָ; תודה, unpointed, is
    the step's. The step is handed the whole text with the app's marks taken out."""
    vowels = step({"תודה": f"תּוֹדָ{S}ה", "לך": f"לְ{V}ךָ{S}"})
    pieces = hebrew_words("תודה לָךְ", vowels)
    assert vowels.calls == ["תודה לך"]
    assert pieces == [(f"תּוֹדָ{S}ה", True), (" ", None), ("לָךְ", False)]
    assert read_in_latin(pieces) == "Todá lakh"


def test_the_apps_words_and_the_steps_are_read_by_their_own_rules_for_a_spoken_shva():
    """The app's word: its first shva spoken under ל (Phonikud's rule, D275 (4)); the step's: only
    where its head wrote meteg, and here it wrote none."""
    vowels = step({"למחר": "לְמָחָר"})
    assert read_in_latin(hebrew_words("לְמָחָר למחר", vowels)) == "Lemakhár lmakhár"


def test_a_text_the_app_pointed_whole_is_not_handed_to_the_step_and_reads_as_before():
    vowels = step({})
    text = f"לְךָ, Dana! עֶ{S}רֶב טוֹב 3"
    assert read_in_latin(hebrew_words(text, vowels)) == hebrew_in_latin(text, False) == "Lekhá, Dana! Érev tov 3"
    assert vowels.calls == []


def test_a_text_with_no_marks_is_handed_to_the_step_as_it_is_and_reads_as_before():
    words = {"שלום": f"שָׁלוֹ{S}ם", "עולם": f"עוֹלָ{S}ם", 'צה"ל': 'צַהַ"ל', "ג'ירפה": f"גִ'ירָפָ{S}ה"}
    vowels = step(words)
    text = "שלום, עולם! Hi 2 צה\"ל ג'ירפה־שלום"
    pieces = hebrew_words(text, vowels)
    assert vowels.calls == [text]
    assert read_in_latin(pieces) == hebrew_in_latin(step(words)(text), True) == \
        "Shalóm, olám! Hi 2 tsahál jirafá-shalóm"


@pytest.mark.parametrize(("text", "handed", "pieces"), [
    # a maqaf joins two words, each pointed by whoever pointed it
    ("כׇּל־הכבוד", "כל־הכבוד", [("כׇּל", False), ("־", None), ("הכבוד", True)]),
    # gershayim inside a word: one word, the app's whole or the step's whole
    ('צה"ל אָמַר', 'צה"ל אמר', [('צה"ל', True), (" ", None), ("אָמַר", False)]),
    ('צַהַ"ל אמר', 'צה"ל אמר', [('צַהַ"ל', False), (" ", None), ("אמר", True)]),
    ("צה״ְל אמר", "צה״ל אמר", [("צה״ְל", False), (" ", None), ("אמר", True)]),  # a mark after the gershayim
    # a geresh after the letter it changes, Hebrew's or an apostrophe, is inside the word
    ("צִ'יפְּס ג'ירפה", "צ'יפס ג'ירפה", [("צִ'יפְּס", False), (" ", None), ("ג'ירפה", True)]),
    ("צ׳ִיפְּס ג׳ירפה", "צ׳יפס ג׳ירפה", [("צ׳ִיפְּס", False), (" ", None), ("ג׳ירפה", True)]),
    # punctuation, digits and Latin letters lie between words, even with no space
    ("ב-2026 שָׁלוֹם GPM.", "ב-2026 שלום GPM.", [("ב", True), ("-2026 ", None), ("שָׁלוֹם", False), (" GPM.", None)]),
    ("הGPM שֶׁלִּי", "הGPM שלי", [("ה", True), ("GPM ", None), ("שֶׁלִּי", False)]),
    ("(לָךְ) «תודה»", "(לך) «תודה»", [("(", None), ("לָךְ", False), (") «", None), ("תודה", True), ("»", None)]),
    # a mark on no Hebrew letter makes no word the app's, and stays where the app wrote it
    ("Aְ שלום", "A שלום", [("Aְ ", None), ("שלום", True)]),
    ("ְשלום לָךְ", "שלום לך", [("ְ", None), ("שלום", True), (" ", None), ("לָךְ", False)]),
])
def test_words_are_told_on_the_text_without_marks_so_the_apps_and_the_steps_are_the_same_words(text, handed, pieces):
    vowels = step({})
    assert hebrew_words(text, vowels) == pieces
    assert vowels.calls == [handed]


def test_an_owners_sentence_to_a_woman_reads_its_last_word_with_its_last_yud():
    """D286: "אני מחכה לך בפארק אהבת חיי", pointed by an app for a woman addressed — חַיַּי was read
    "khayá", its last yud dropped as the second of a pair."""
    assert hebrew_in_latin("אֲנִי מְחַכֶּה לָךְ בַּפַּארְק, אַהֲבַת חַיַּי", False) == \
        "Aní mekhaké lakh bapárk, ahavát khayái"


# --- what the speech model is handed: the reading with no stress mark (D291) ---


def unstressed(latin):
    """A reading with its acute accents taken out, and nothing else changed."""
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", latin).replace("\u0301", ""))


def no_step(text):
    raise AssertionError(f"the Hebrew step's model was run on {text!r}")


@pytest.mark.parametrize(("pointed", "latin"), TABLE)
def test_each_rule_of_the_table_read_with_no_stress_mark_is_the_same_reading_less_its_accent(pointed, latin):
    assert read_in_latin([("x ", None), (pointed, True)], stress=False) == f"x {unstressed(latin)}"


def test_what_the_model_is_handed_for_hebrew_has_no_stress_mark():
    """The owner's blind listening (2026-12-06): the marks made the accent worse. The step still
    points and reads every word; only the accents it would write are left out — on the step's
    words and on an app's, its ole included, and on a capital that begins a sentence."""
    vowels = step({"תודה": f"תּוֹדָ{S}ה", "רבה": f"רַבָּ{S}ה"})
    assert read_aloud("תודה רבה", vowels, lambda: None) == ("Toda raba", True)
    assert vowels.calls == ["תודה רבה"], "the step is run as before"
    pointed = "אֲנִי מְחַכֶּה לָךְ בַּפַּארְק, אַהֲבַת חַיַּי"
    assert read_aloud(pointed, no_step, lambda: None) == ("Ani mekhake lakh bapark, ahavat khayai", True)
    assert hebrew_in_latin(pointed, False) == "Aní mekhaké lakh bapárk, ahavát khayái", "the reading keeps its stress"
    assert read_aloud(f"עֶ{S}רֶב טוֹב", no_step, lambda: None) == ("Erev tov", True), "not \"Érev\""


@pytest.mark.parametrize("text", ["Café au lait, s'il vous plaît", "Aní mekhaké lakh bapárk", "ÉTÉ naïve"])
def test_latin_an_app_wrote_itself_is_handed_over_as_sent_accents_and_all(text):
    assert read_aloud(text, no_step, lambda: None) == (text, False)
    assert read_aloud(text, None, lambda: None) == (text, False), "a build without the step: as before"
    assert read_aloud(f"{text} שָׁלוֹם", no_step, lambda: None) == (f"{text} shalom", True), \
        "beside Hebrew the reading runs, and the app's Latin is still as sent"


def test_in_a_mixed_text_only_the_hebrew_loses_its_marks_and_the_apps_latin_keeps_them():
    """Hebrew words the step pointed and words the app pointed are read with no stress mark; Latin
    the app wrote beside them — the owner's own hand spelling, say — keeps every accent it has."""
    vowels = step({"שלום": f"שָׁלוֹ{S}ם", "עולם": f"עוֹלָ{S}ם"})
    said, hebrew = read_aloud(f"Café שלום, bapárk עולם! Ahavát חַיַּ{S}י.", vowels, lambda: None)
    assert hebrew is True and said == "Café shalom, bapárk olam! Ahavát khayai."
    assert vowels.calls == ["Café שלום, bapárk עולם! Ahavát חיי."]
    assert read_aloud("Mélange שָׁלוֹם", None, lambda: None) == ("Mélange שָׁלוֹם", False), \
        "a build without the step hands it over as written, as before"
