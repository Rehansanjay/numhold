# numhold

Don't end the caller's turn in the middle of a number. For Pipecat and LiveKit Agents.

People read phone numbers, PIN codes and account numbers in chunks: "nine eight four zero one ... two three four five six". A voice agent tuned to reply quickly hears the pause, decides the caller has finished, and answers with half a number.

numhold is a small check that sits in front of whatever turn detection you use. When the detector says "finished", numhold looks at the transcript so far, and at what the agent just asked. If a number is clearly still coming, it waits until the caller speaks again or 2 s of silence pass. Turns with no number in them are not touched.

## Listen

Same Pipecat bot (Smart Turn v3, Pipecat 1.15), same caller audio, a 1 s pause in the middle of the number:

- [`audio/smart_turn_without_hold.wav`](audio/smart_turn_without_hold.wav): the turn ends after "nine eight four zero one". The agent says "I heard 98401. Now please repeat your PIN code."
- [`audio/smart_turn_with_hold.wav`](audio/smart_turn_with_hold.wav): the agent waits, then reads back all ten digits.

## How often it happens

341 numbers read out by real speakers (188 Indian English, 153 Hindi). At every pause inside or just before the number, each setup was asked whether the caller had finished. A number counts as cut off if any of its pauses ends the turn.

| Turn detection | English | Hindi | All |
|---|---|---|---|
| Silence timer, 0.5 s | 11% -> 3% | 27% -> 8% | 18% -> 6% |
| Pipecat Smart Turn v3 | 28% -> 5% | 33% -> 12% | 30% -> 8% |
| LiveKit audio turn detector (v1-mini), default settings | 15% -> 1% | 22% -> 5% | 18% -> 3% |
| LiveKit text turn detector, default settings | 6% -> 2% | 9% -> 4% | 8% -> 3% |
| LiveKit text turn detector, tuned fast | 40% -> 9% | 38% -> 15% | 39% -> 11% |

Left of the arrow: cut off without numhold. Right: with it.

**What it costs:** at the real end of what each speaker said, numhold held 18 of 312 turns (6%), adding up to 2 s before the agent replied. With LiveKit's audio detector the average wait at the end went from 603 to 709 ms.

**Control:** at the real end of speech, Smart Turn correctly said "finished" 87% of the time, so the model is working normally on this audio. The mid-number cut-offs are pauses that sound finished.

**On real phone lines:** calls to five voice-AI demo lines in India cut off 1 of 16 paused numbers, but only because the agents waited about 2.1 s after everything. See [docs/real-calls.md](docs/real-calls.md).

**Hinglish spellings:** speech-to-text writes the same digits as "nine eight", "नौ आठ", "nau aath", "नाइन एट" or a mix. numhold reads all of them. With the stored transcripts re-spelled each way, LiveKit's audio detector with numhold cuts off 9 or 10 of the 341 numbers, whichever spelling is used (62 without numhold). Only the spelling is simulated here: the audio is the same, and it hasn't been tested on people speaking Hinglish. Run `python eval/hinglish.py`.

**Numbers read in pairs:** 98 40 is often said as "अट्ठानवे चालीस", "atthanve chalis" or "नाइंटी एट फोर्टी". numhold knows the Hindi words for 10 to 99 in both scripts, with their common spellings. With the same transcripts re-spelled in pairs, 9 or 10 of the 341 numbers are cut off; before these words were added it was 21 to 32. The re-spelling uses numhold's own word list, so this shows the rule works on words it knows, not how often speech-to-text writes a spelling it doesn't.

**What speech-to-text writes for pairs:** `eval/pairs_stt.py` has a synthetic voice say 24 made-up mobile numbers at 8 kHz, 20 of them in pairs, with a pause partway, streamed live to Deepgram nova-3. With `language=hi`, Hindi pairs came back as Hindi words ("अट्ठासी चौरासी") and English pairs as digits ("76 73"). Half a second into the pause, numhold held on all 12 Hindi-pair numbers; the version without these words held on 1. With `language=multi` it held on 11 of 12, but Deepgram got all ten digits right on only 7 of the 12, against 12 of 12 with `hi`. That is a small test with computer voices, not callers.

**In a Pipecat pipeline:** `eval/pipecat_pairs_check.py` plays those 12 Hindi-pair numbers, each with a 1.5 s pause partway, through Pipecat 1.19's own turn handling with Smart Turn v3. Pipecat replied in the middle of 11 of them. With numhold it replied in the middle of none, and answered just as fast once the number was finished (median about 0.5 s either way). Same computer voices, and the words were supplied rather than transcribed.

**Turkish phone-line recordings, by someone else:** Doruk Dumlu [ran Smart Turn over Turkish role-play calls](https://github.com/dorukdumlu/santral-numbers/blob/main/streaming/SMART.md). It said "finished" at a pause in 33 of the 41 numbers that had one. numhold wasn't run on this data, so it tests Smart Turn only, and it is small: 30 calls, ten speakers.

**Early-start predictors:** [Rabel Bell](https://github.com/rabellabs/bell-benchmark) doesn't end turns. It starts the LLM early on a guess that the sentence is finished, and drops that reply if the caller keeps talking. Rabel ran Bell over the same 461 pauses ([results](https://github.com/rabellabs/bell-benchmark/issues/1)). It guessed "finished" at 4 of them (0.9%: English 3 of 160, Hindi 1 of 301), all mid-number. Each guess costs one LLM call that gets thrown away; it never cuts the caller off. numhold holds 3 of the 4. The other was a full ten-digit number the caller then added to. It held 2 until it learned to read numbers said in groups, such as "eight crore forty seven...".

## Use it with Pipecat

```python
from pipecat_numhold import AgentTextRecorder, NumberHoldSmartTurn

hold = NumberHoldSmartTurn(turn_analyzer=LocalSmartTurnAnalyzerV3())
aggregators = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
    user_turn_strategies=UserTurnStrategies(stop=[hold])))

pipeline = Pipeline([transport.input(), stt, aggregators.user(), llm, tts,
                     AgentTextRecorder(hold), transport.output(), aggregators.assistant()])
```

`NumberHoldSpeechTimeout(user_speech_timeout=...)` does the same over a plain silence timer. `AgentTextRecorder` tells the hold what the agent just asked. On a real call people answer "what's your mobile number?" with the digits alone, so the expected length of the number is in the question.

## Use it with LiveKit Agents

```python
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit_numhold import NumberHoldTurnDetector

session = AgentSession(
    ...,
    turn_handling={
        "turn_detection": NumberHoldTurnDetector(MultilingualModel()),
        "endpointing": {"min_delay": 0.3, "max_delay": 2.0},
    },
)
```

When LiveKit asks whether the caller has finished and a number is clearly unfinished, it answers "not finished", so LiveKit waits up to `max_delay` instead of `min_delay`; the caller carrying on cancels the wait as usual. Otherwise the wrapped model answers, unchanged. LiveKit passes the turn detector the conversation so far, so the agent's question is picked up without any extra wiring. `NumberHoldTurnDetector()` with no model works for agents that end turns on silence alone. This one is for the turn detectors that read the transcript (MultilingualModel, EnglishModel). Tested with livekit-agents 1.8.11.

For LiveKit's audio turn detector (`inference.TurnDetector`):

```python
from livekit_numhold_audio import NumberHoldAudioTurnDetector

detector = NumberHoldAudioTurnDetector()  # same arguments as inference.TurnDetector
session = AgentSession(..., turn_handling={"turn_detection": detector})
detector.attach(session)  # before session.start()
```

That detector never sees the words, so the hold follows the session's live transcript. It needs an STT in the session, and one detector per session. A hold lasts `max_delay` (2.5 s by default with this detector). Tested with livekit-agents 1.9.7. The scores in the table are for v1-mini, the model that runs on your own machine; the cloud v1 model was not scored.

Three checks, all run with `python` from a LiveKit environment:

- `eval/livekit_session_check.py` runs a real `AgentSession` with LiveKit's own fake VAD, STT, LLM and TTS (needs a livekit/agents checkout beside this repo). A caller says "my mobile number is nine eight four zero one", pauses 1 s, then "two three four five six". Tuned to reply fast, the agent gets two turns without the hold and answers half the number. With `NumberHoldTurnDetector` it gets one turn with all ten digits. A turn with no number is left alone.
- `eval/livekit_audio_session_check.py` does the same for the audio detector, with the model replaced by one that always says "finished". It also checks that a number the caller never finishes is let go after `max_delay` and doesn't hold the next turn.
- `eval/livekit_model_check.py` wraps the real MultilingualModel. The model alone already waits after "nine eight four zero one" (0.001, below its English threshold of 0.011), but says "finished" after the PIN code's "six zero zero" (0.075). The wrapper holds there, and returns exactly the model's answer everywhere else.

## The rule on its own

The rule itself is [`numhold.py`](numhold.py), plain Python with no dependencies, so it can sit in front of any framework's turn detection:

```python
from numhold import number_in_progress

number_in_progress("my phone number is nine eight four zero one")
# (True, '5 of 10+ digits')
number_in_progress("9840012345", asked="What's your mobile number?")
# (False, '')
```

`digits_at_end(text)` returns the digits themselves (`"मेरा नंबर अस्सी उनतीस साठ"` → `"802960"`). Pass them to the LLM with the words: in test calls the transcript had all ten digits, and the model still told the caller it had heard six or eight.

## Limits

- The clips are people **reading prompted sentences** (AI4Bharat Svarah and Lahaja), resampled to 8 kHz. They are not real phone calls. The phone band isn't the cause: on the original 16 kHz audio Smart Turn still cuts off 27% of numbers (English 24%, Hindi 30%). Callers reading a number off a card probably pause longer than this, so real cut-off rates may be higher.
- English and Hindi only, including Hindi digits in Latin letters and English digits in Devanagari. It knows mobile numbers, PIN codes, OTPs, Aadhaar, UAN, IFSC, and generic "number / ID / account". It works on digits said one at a time, written as digits, or read in groups after a lead-in ("ninety eight four zero", "eight crore forty seven"). Hindi group words work in both scripts, except "saath" for 60 in Latin letters, which is read as an ordinary word because it usually means "with". It does not hold for amounts ("twenty thousand").
- It reads the transcript, so it can only hold if the speech-to-text has caught up with the words before the pause. In the live tests (Deepgram streaming) it had.
- Agents that wait a long time before replying (1.5 s and more) rarely cut people off. They pay for it on every reply instead. numhold is for agents that want to reply fast.
- Smart Turn's numbers move a little with the onnxruntime version: 30% with onnxruntime 1.31, 32% with 1.24, on the same model file. Scores near the 0.5 threshold flip.

## Reproduce

Re-score from the included per-pause data. This takes a few seconds and needs no keys:

```
python eval/fix_eval.py
python eval/lk_audio_turns.py compare    # LiveKit's audio turn detector
python eval/hinglish.py                  # the same, with Hinglish spellings
python eval/pairs_stt.py score           # Hindi number pairs, from saved Deepgram transcripts
python eval/pipecat_pairs_check.py       # the same numbers through Pipecat (needs the audio from pairs_stt.py)
```

To rebuild the data from the audio:

1. Download the Svarah and Lahaja parquet files from Hugging Face (`ai4bharat/Svarah`, `ai4bharat/Lahaja`; you may have to accept the dataset terms) into `eval/data/svarah/data/` and `eval/data/lahaja/data/`.
2. Run, from `eval/`:

```
python scan.py               # find clips with numbers
python bench.py prep         # clips -> 8 kHz wav
python turns.py words        # word timings (Deepgram batch API, DEEPGRAM_API_KEY); included as results/deepgram_words.jsonl
python turns.py analyse      # pause lengths inside numbers -> results/turn_gaps.csv
python turns.py smartturn    # Smart Turn v3 at every pause (needs pipecat-ai)
python lk_turns.py export    # pauses for the LiveKit model
python lk_turns.py score     # LiveKit multilingual turn detector (needs livekit-plugins-turn-detector)
python lk_audio_turns.py score   # LiveKit audio turn detector (needs livekit-local-inference), about 8 min
python fix_eval.py
```

## Credits

Audio and transcripts: AI4Bharat [Svarah](https://huggingface.co/datasets/ai4bharat/Svarah) and [Lahaja](https://huggingface.co/datasets/ai4bharat/Lahaja), CC BY 4.0.

MIT licensed. Rehan Sanjay.
