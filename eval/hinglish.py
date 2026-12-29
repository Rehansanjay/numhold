"""Hinglish check: the same 341 numbers and pauses, with the digits spelled other ways.

Speech-to-text writes Hinglish in several ways: Hindi digits in Latin letters ("nau aath"),
English digits in Devanagari ("नाइन एट"), or a mix. This re-spells the digit words in the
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
VALUE = {w: i for words in (ENGLISH, HINDI) for i, w in enumerate(words)}

# Ordinary Hinglish that ends in a word that is also a digit, or in a small count. None is a
# number being read out, so any hold here is a wasted wait. Written by hand.
ORDINARY = """apna number do|mujhe account number do|please mera otp do|what should I do|bas itna kar do
mujhe batao kya karna hai do|ticket cancel kar do|order wapas kar do|mera refund de do|address change kar do
she is a teen|mera beta teen|gaadi ka char|wahan ek|main kal aaunga saath|haan theek hai|nahi chahiye
मुझे ये चीज़ एट|दिल्ली टू|इसका सेवन|घना वन|यह आपके फोर|how can I do|will do|yes I do|can you do|what does one do
aap kya kar sakte ho|call back karo please|thanks bhai|number galat hai|pin code galat hai""".replace("\n", "|").split("|")


def load(directory):
    spec = importlib.util.spec_from_file_location("rule", Path(directory) / "numhold.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.number_in_progress


def respell(text, words, seed):
    if words is None:
        return text
    rng = random.Random(seed)  # the same word gets the same spelling at every pause of a clip

    def swap(m):
        v = VALUE.get(m.group().lower())
        return m.group() if v is None else rng.choice(words)[v]
    return re.sub(r"[a-zA-Zऀ-ॣ]+", swap, text)


def main():
    rule = load(sys.argv[1] if len(sys.argv) > 1 else ROOT.parent)
    recs = [json.loads(x) for x in (ROOT / "results" / "lk_pauses.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = list(csv.DictReader(open(ROOT / "results" / "lk_audio_turns.csv", encoding="utf-8")))
    alone = 0
    for name, words in STYLES.items():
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
