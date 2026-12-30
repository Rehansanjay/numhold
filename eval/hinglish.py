"""Hinglish check: the same 341 numbers and pauses, with the digits spelled other ways.

Speech-to-text writes Hinglish in several ways: Hindi digits in Latin letters ("nau aath"),
English digits in Devanagari ("नाइन एट"), or a mix. People also read numbers in pairs, "98 40"
as "अट्ठानवे चालीस". This re-spells the digit words in the
stored transcripts and counts the numbers cut off by LiveKit's audio turn detector at its
default settings (results/lk_audio_turns.csv), with the numhold.py given.

The audio and its pauses are unchanged. Only the spelling is simulated: these are not
transcripts of people speaking Hinglish.

    python hinglish.py [directory holding another numhold.py]
"""
import csv
import importlib.util
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
LO, HI = 0.3, 2.5
ENGLISH = "zero one two three four five six seven eight nine".split()
HINDI = "शून्य एक दो तीन चार पांच छह सात आठ नौ".split()
ROMAN = "shunya ek do teen chaar paanch chhe saat aath nau".split()
DEVANAGARI_ENGLISH = "ज़ीरो वन टू थ्री फोर फाइव सिक्स सेवन एट नाइन".split()
STYLES = {"as transcribed": None, "nine eight": [ENGLISH], "नौ आठ": [HINDI], "nau aath": [ROMAN],
          "नाइन एट": [DEVANAGARI_ENGLISH], "mixed: nau eight": [ROMAN, ENGLISH]}
# The same digits read two at a time: 9 8 4 0 -> 98 40.
PAIRS = {"अट्ठानवे चालीस": "hindi", "atthanve chalis": "latin", "नाइंटी एट फोर्टी": "devanagari english",
         "ninety eight forty": "english"}
VALUE = {w: i for words in (ENGLISH, HINDI) for i, w in enumerate(words)}

# Ordinary Hinglish that ends in a word that is also a digit, or in a small count. None is a
# number being read out, so any hold here is a wasted wait. Written by hand.
ORDINARY = """apna number do|mujhe account number do|please mera otp do|what should I do|bas itna kar do
mujhe batao kya karna hai do|ticket cancel kar do|order wapas kar do|mera refund de do|address change kar do
she is a teen|mera beta teen|gaadi ka char|wahan ek|main kal aaunga saath|haan theek hai|nahi chahiye
मेरी उम्र तीस|मुझे पच्चीस|कुल पचास|ट्रेन नंबर नहीं पता|मेरे पास बीस|समय सुबह दस|बस फिफ्टी|main pachis saal ka hoon
bas das|total pachas|kal subah das|meri umar tees|umar assi|mere saath|sab ke saath|do sau|paanch sau|ek hazaar
मुझे ये चीज़ एट|दिल्ली टू|इसका सेवन|घना वन|यह आपके फोर|how can I do|will do|yes I do|can you do|what does one do
aap kya kar sakte ho|call back karo please|thanks bhai|number galat hai|pin code galat hai""".replace("\n", "|").split("|")


def load(directory):
    spec = importlib.util.spec_from_file_location("rule", Path(directory) / "numhold.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The words for 10 to 99 always come from this repo, so another version is scored on the same text.
WORDS = load(ROOT.parent)


def respell(text, words, seed):
    if words is None:
        return text
    if isinstance(words, str):
        return in_pairs(text, words)
    rng = random.Random(seed)  # the same word gets the same spelling at every pause of a clip

    def swap(m):
        v = VALUE.get(m.group().lower())
        return m.group() if v is None else rng.choice(words)[v]
    return re.sub(r"[a-zA-Zऀ-ॣ]+", swap, text)


def _pair_word(n, style):
    if style in ("hindi", "latin"):
        word = (WORDS.HINDI_GROUPS if style == "hindi" else WORDS.LATIN_GROUPS).split()[n - 10].split("/")[0]
        return "saath" if word == "-" else word
    units = ENGLISH if style == "english" else DEVANAGARI_ENGLISH
    if n < 20:
        return ("ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen" if style == "english" else
                "टेन इलेवन ट्वेल्व थर्टीन फोर्टीन फिफ्टीन सिक्सटीन सेवनटीन एटीन नाइनटीन").split()[n - 10]
    tens = ("twenty thirty forty fifty sixty seventy eighty ninety" if style == "english" else
            "ट्वेंटी थर्टी फोर्टी फिफ्टी सिक्सटी सेवंटी एटी नाइंटी").split()[n // 10 - 2]
    return tens + (" " + units[n % 10] if n % 10 else "")


def in_pairs(text, style):
    """Join digit words two at a time, from the start of each run. A pair can't start with 0."""
    singles = {"hindi": HINDI, "latin": ROMAN, "english": ENGLISH}.get(style, DEVANAGARI_ENGLISH)
    out, words, i = [], text.split(), 0
    while i < len(words):
        a = VALUE.get(words[i].lower())
        b = VALUE.get(words[i + 1].lower()) if i + 1 < len(words) else None
        if a and b is not None:
            out.append(_pair_word(10 * a + b, style))
            i += 2
        else:
            out.append(words[i] if a is None else singles[a])
            i += 1
    return " ".join(out)


def main():
    rule = load(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent).number_in_progress
    recs = [json.loads(x) for x in (ROOT / "results" / "lk_pauses.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = list(csv.DictReader(open(ROOT / "results" / "lk_audio_turns.csv", encoding="utf-8")))
    alone = 0
    for name, words in {**STYLES, **PAIRS}.items():
        cut = held = ends = alone = 0
        for rec, row in zip(recs, rows):
            th = float(row["threshold"])

            def is_cut(p, q, hold):
                w = HI if p < th or (hold and rule(respell(q["text"], words, rec["id"]))[0]) else LO
                return q["gap"] > w

            pauses = [(p, q) for q, p in zip(rec["pauses"], json.loads(row["pauses"])) if p is not None]
            alone += any(is_cut(p, q, False) for p, q in pauses)
            cut += any(is_cut(p, q, True) for p, q in pauses)
            if row["end"]:
                ends += 1
                held += rule(respell(rec["full"], words, rec["id"]))[0]
        print(f"{name:18s} cut off {cut:3d}/{len(recs)} = {100 * cut / len(recs):.0f}%   held at the end {held}/{ends}")
    print(f"{'without numhold':18s} cut off {alone:3d}/{len(recs)} = {100 * alone / len(recs):.0f}%")
    wasted = [s for s in ORDINARY if rule(s)[0]]
    print(f"ordinary sentences held: {len(wasted)}/{len(ORDINARY)} {wasted}")


if __name__ == "__main__":
    main()
