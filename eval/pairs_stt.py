"""How does real speech-to-text write a Hindi phone number said in pairs, and does numhold wait?

Sarvam's voice says made-up mobile numbers with a pause in the middle, at 8 kHz. The audio is
streamed in real time to Deepgram (nova-3, "hi" and "multi"), and the transcript the agent
would have 0.5 s into the pause is given to numhold.

These are synthetic voices, not callers. Needs SARVAM_API_KEY and DEEPGRAM_API_KEY.

    python pairs_stt.py          # speak, transcribe and score
    python pairs_stt.py score    # score the saved transcripts again
"""
import asyncio
import base64
import io
import json
import os
import random
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT))
from hinglish import HINDI, _pair_word  # noqa: E402
from numhold import number_in_progress  # noqa: E402

OUT = ROOT / "results" / "pairs_stt.jsonl"
AUDIO = ROOT / "data" / "pairs"
VOICES = ["shubh", "priya", "aditya", "ritu"]
PAUSE_S, READ_AT_S, TAIL_S = 1.5, 0.5, 1.5
LANGS = ("hi", "multi")


def clips():
    rng = random.Random(7)
    out = []
    for i in range(24):
        style = "hindi" if i < 12 else "devanagari english" if i < 20 else "digits"
        # pairs without a leading 0, so every pair is one number word or phrase
        pairs = [rng.randint(70, 99)] + [rng.randint(10, 99) for _ in range(4)]
        if style == "digits":
            said = [" ".join(HINDI[int(d)] for d in str(p)) for p in pairs]
        else:
            said = [_pair_word(p, style) for p in pairs]
        cut = 2 + i % 2
        out.append({"id": i, "style": style, "voice": VOICES[i % 4], "digits": "".join(map(str, pairs)),
                    "before": "मेरा मोबाइल नंबर है " + " ".join(said[:cut]), "after": " ".join(said[cut:])})
    return out


async def speak(http, text, voice, path):
    if not path.exists():
        body = {"text": text, "target_language_code": "hi-IN", "speaker": voice, "model": "bulbul:v3",
                "speech_sample_rate": 8000}
        async with http.post("https://api.sarvam.ai/text-to-speech", json=body,
                             headers={"api-subscription-key": os.environ["SARVAM_API_KEY"]}) as r:
            if r.status != 200:
                raise RuntimeError(f"Sarvam {r.status}: {(await r.text())[:300]}")
            path.write_bytes(base64.b64decode((await r.json())["audios"][0]))
    with wave.open(io.BytesIO(path.read_bytes())) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (8000, 1, 2)
        return w.readframes(w.getnframes())


def trim(pcm):
    """Drop the near-silence at both ends, so the pause is as long as we say it is."""
    import numpy as np
    x = np.frombuffer(pcm, dtype="<i2")
    loud = np.flatnonzero(np.abs(x.astype(int)) > 300)
    return x[loud[0]:loud[-1] + 1].tobytes()


async def transcribe(http, before, after, lang):
    """The transcript READ_AT_S into the pause, and the one at the end."""
    def quiet(s):
        return b"\0" * (int(8000 * s) * 2)

    url = (f"wss://api.deepgram.com/v1/listen?model=nova-3&language={lang}&encoding=linear16&sample_rate=8000"
           "&channels=1&smart_format=true&punctuate=true&interim_results=true&endpointing=300")
    audio = quiet(0.3) + before + quiet(PAUSE_S) + after + quiet(TAIL_S)
    read_at = 0.3 + len(before) / 16000 + READ_AT_S
    finals, interim, seen = [], "", None
    async with http.ws_connect(url, headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}"}) as ws:
        async def send():
            nonlocal seen
            loop = asyncio.get_running_loop()
            start = loop.time()
            for i in range(0, len(audio), 320):
                at = i / 16000
                await asyncio.sleep(max(0, start + at - loop.time()))
                if seen is None and at >= read_at:
                    seen = " ".join(finals + [interim]).strip()
                await ws.send_bytes(audio[i:i + 320])
            await ws.send_str('{"type": "CloseStream"}')

        sender = asyncio.create_task(send())
        async for msg in ws:
            m = json.loads(msg.data) if msg.type.name == "TEXT" else {}
            if m.get("type") == "Results":
                text = m["channel"]["alternatives"][0]["transcript"]
                if m["is_final"]:
                    finals += [text] if text else []
                    interim = ""
                else:
                    interim = text
        await sender
    return seen, " ".join(finals)


async def run():
    import aiohttp
    AUDIO.mkdir(parents=True, exist_ok=True)
    voices, lines = asyncio.Semaphore(4), asyncio.Semaphore(8)
    async with aiohttp.ClientSession() as http:
        async def one(c):
            parts = []
            for part in ("before", "after"):
                async with voices:
                    parts.append(trim(await speak(http, c[part], c["voice"], AUDIO / f"{c['id']:02d}_{part}.wav")))

            async def listen(lang):
                async with lines:
                    return await transcribe(http, *parts, lang)
            for lang, (seen, full) in zip(LANGS, await asyncio.gather(*map(listen, LANGS))):
                c[lang] = {"pause": seen, "end": full}
            return c
        done = await asyncio.gather(*map(one, clips()))
    OUT.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in done), encoding="utf-8")


def score():
    rows = [json.loads(x) for x in OUT.read_text(encoding="utf-8").splitlines()]
    for lang in LANGS:
        for style in dict.fromkeys(r["style"] for r in rows):
            sub = [r for r in rows if r["style"] == style]
            held = sum(number_in_progress(r[lang]["pause"])[0] for r in sub)
            late = sum(number_in_progress(r[lang]["end"])[0] for r in sub)
            print(f"{lang:6s}{style:20s} waits at the pause {held}/{len(sub)}   still waiting at the end {late}/{len(sub)}")
    for r in rows:
        for lang in LANGS:
            p, e = r[lang]["pause"], r[lang]["end"]
            print(f"{r['id']:2d} {lang:5s} {r['digits']} {'wait' if number_in_progress(p)[0] else 'CUT '} | {p} || {e}"
                  f"{'  [still waiting]' if number_in_progress(e)[0] else ''}")


if __name__ == "__main__":
    if sys.argv[1:] != ["score"]:
        asyncio.run(run())
    score()
