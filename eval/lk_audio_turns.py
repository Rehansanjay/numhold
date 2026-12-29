"""Turn-taking test, part 4: LiveKit's audio turn detector (turn-detector-v1-mini) at the same pauses.

LiveKit asks this model after 200 ms of silence. Below the language's threshold the
agent waits `max_delay`, otherwise `min_delay`, both counted from the end of speech.
A numhold hold also waits `max_delay`, as in livekit_numhold_audio.py.
A number is cut off if one of its pauses is longer than that wait.

    python lk_audio_turns.py score      # clips -> results/lk_audio_turns.csv (needs livekit-local-inference; about 8 min)
    python lk_audio_turns.py compare    # with and without numhold, from the CSV, in seconds
"""
import csv
import json
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).parent
CLIPS = ROOT / "data" / "clips"
PAUSES = ROOT / "results" / "lk_pauses.jsonl"
OUT = ROOT / "results" / "lk_audio_turns.csv"
DELAYS = [(0.3, 2.5), (0.5, 2.5), (0.5, 1.0)]  # LiveKit's defaults with this detector, then two retuned pairs


def score():
    import livekit.local_inference as li
    import numpy as np

    thr = {"svarah": li.EOT_THRESHOLDS["en"], "lahaja": li.EOT_THRESHOLDS["hi"]}
    eot = li.EOT()

    def load(clip_id):  # 8 kHz -> 16 kHz, band-limited
        with wave.open(str(CLIPS / f"{clip_id}.wav")) as w:
            x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float64)
        up = np.zeros(len(x) + 1, dtype=complex)
        spectrum = np.fft.rfft(x)
        up[: len(spectrum)] = spectrum
        return np.clip(np.round(np.fft.irfft(up, 2 * len(x)) * 2), -32768, 32767).astype(np.int16)

    def speech_span(pcm):
        vad = li.VAD()
        on = [i for i in range(0, len(pcm) - 511, 512) if vad.predict(pcm[i:i + 512]) >= 0.5]
        return (on[0], on[-1] + 512) if on else None

    def p_end(pcm, start, silence_from):
        end = silence_from + 3200
        turn = pcm[start:end]
        turn = np.concatenate([turn, np.zeros(end - start - len(turn), dtype=np.int16)])
        return float(eot.predict(turn[-li.EOT_MAX_SAMPLES:].copy(), turn_samples=len(turn)))

    rows = []
    for line in PAUSES.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        pcm = load(rec["id"])
        start, stop = speech_span(pcm)
        # None: the pause starts before the VAD hears any speech, so LiveKit would not ask
        probs = [p_end(pcm, start, t) if (t := int(p["t"] * 16000)) > start else None for p in rec["pauses"]]
        rows.append({"id": rec["id"], "span": rec["span"], "dataset": rec["dataset"],
                     "threshold": round(thr[rec["dataset"]], 4),
                     "pauses": json.dumps([p if p is None else round(p, 4) for p in probs]),
                     "end": round(p_end(pcm, start, stop), 4) if rec["span"] == 0 else ""})
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def compare():
    sys.path.insert(0, str(ROOT.parent))
    from numhold import number_in_progress

    recs = [json.loads(line) for line in PAUSES.read_text(encoding="utf-8").splitlines()]
    rows = list(csv.DictReader(open(OUT, encoding="utf-8")))
    assert [(r["id"], str(r["span"])) for r in recs] == [(r["id"], r["span"]) for r in rows]

    for lo, hi in DELAYS:
        print(f"min_delay {lo} s, max_delay {hi} s (a hold waits max_delay)")
        for ds, label in (("svarah", "English"), ("lahaja", "Hindi"), (None, "All")):
            out = []
            for hold in (False, True):
                cut = total = held = 0
                waits = []
                for rec, row in zip(recs, rows):
                    if ds and rec["dataset"] != ds:
                        continue

                    def wait(p, text):
                        w = hi if p < float(row["threshold"]) else lo
                        return hi if hold and number_in_progress(text)[0] else w

                    total += 1
                    cut += any(p is not None and q["gap"] > wait(p, q["text"])
                               for q, p in zip(rec["pauses"], json.loads(row["pauses"])))
                    if row["end"]:
                        waits.append(wait(float(row["end"]), rec["full"]))
                        held += number_in_progress(rec["full"])[0]
                out.append((cut, 1000 * sum(waits) / len(waits)))
            (a, wa), (b, wb) = out
            print(f"  {label:8s} cut off {a}/{total} = {100*a/total:.0f}%  ->  {b}/{total} = {100*b/total:.0f}%"
                  f"   | mean wait at the end {wa:.0f} -> {wb:.0f} ms, held {held}/{len(waits)}")


if __name__ == "__main__":
    {"score": score, "compare": compare}[sys.argv[1]]()
