"""Does Pipecat answer in the middle of a Hindi phone number, with and without numhold?

Plays the 12 Hindi-pair numbers from pairs_stt.py (synthetic voice, 1.5 s pause partway) in
real time through Pipecat's own user aggregator, Silero VAD and Smart Turn v3. Speech-to-text
is replaced by the words that were spoken, arriving 0.35 s after each part. Every time the
LLM would be run is a reply; more than one means the agent answered half a number.

Needs pipecat-ai and the audio from `python pairs_stt.py` in data/pairs.

    python pipecat_pairs_check.py
"""
import asyncio
import importlib.metadata
import sys
import wave
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pairs_stt import AUDIO, PAUSE_S, clips, trim  # noqa: E402
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3  # noqa: E402
from pipecat.audio.vad.silero import SileroVADAnalyzer  # noqa: E402
from pipecat.frames.frames import InputAudioRawFrame, LLMContextFrame, TranscriptionFrame  # noqa: E402
from pipecat.pipeline.pipeline import Pipeline  # noqa: E402
from pipecat.pipeline.worker import PipelineParams, PipelineWorker  # noqa: E402
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.processors.aggregators.llm_response_universal import (  # noqa: E402
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameProcessor  # noqa: E402
from pipecat.turns.user_stop.turn_analyzer_user_turn_stop_strategy import (  # noqa: E402
    TurnAnalyzerUserTurnStopStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies  # noqa: E402
from pipecat.workers.runner import WorkerRunner  # noqa: E402
from pipecat_numhold import NumberHoldSmartTurn  # noqa: E402

STT_DELAY_S, LEAD_S, TAIL_S = 0.35, 0.5, 3.5


class Replies(FrameProcessor):
    """Notes when the LLM would have been run."""

    def __init__(self):
        super().__init__()
        self.at = []

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame):
            self.at.append(asyncio.get_running_loop().time())
        await self.push_frame(frame, direction)


async def play(clip, stop_strategy):
    """Reply times, in seconds after the caller finished the number. Negative is too early."""
    parts = []
    for part in ("before", "after"):
        with wave.open(str(AUDIO / f"{clip['id']:02d}_{part}.wav")) as w:
            parts.append(trim(w.readframes(w.getnframes())))

    def quiet(s):
        return b"\0" * (int(8000 * s) * 2)

    audio = quiet(LEAD_S) + parts[0] + quiet(PAUSE_S) + parts[1] + quiet(TAIL_S)
    paused = LEAD_S + len(parts[0]) / 16000
    finished = paused + PAUSE_S + len(parts[1]) / 16000
    words = [(paused + STT_DELAY_S, clip["before"]), (finished + STT_DELAY_S, clip["after"])]

    aggregators = LLMContextAggregatorPair(LLMContext(), user_params=LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(), user_turn_strategies=UserTurnStrategies(stop=[stop_strategy])))
    replies = Replies()
    worker = PipelineWorker(Pipeline([aggregators.user(), replies]),
                            params=PipelineParams(audio_in_sample_rate=8000, audio_out_sample_rate=8000))
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    running = asyncio.create_task(runner.run())
    await asyncio.sleep(0.5)
    now = asyncio.get_running_loop().time
    start = now()
    for i in range(0, len(audio), 320):
        at = i / 16000
        await asyncio.sleep(max(0, start + at - now()))
        while words and at >= words[0][0]:
            await worker.queue_frames([TranscriptionFrame(words.pop(0)[1], "caller", str(at))])
        await worker.queue_frames([InputAudioRawFrame(audio=audio[i:i + 320], sample_rate=8000, num_channels=1)])
    await worker.cancel()
    await running
    return [round(t - start - finished, 2) for t in replies.at]


async def main():
    logger.remove()
    print("pipecat-ai", importlib.metadata.version("pipecat-ai"))
    numbers = [c for c in clips() if c["style"] == "hindi"]
    limit = asyncio.Semaphore(12)  # calls at once, so the models keep up with real time

    async def one(clip, strategy):
        async with limit:
            return await play(clip, strategy(turn_analyzer=LocalSmartTurnAnalyzerV3()))

    for name, strategy in (("Smart Turn", TurnAnalyzerUserTurnStopStrategy), ("with numhold", NumberHoldSmartTurn)):
        results = await asyncio.gather(*(one(c, strategy) for c in numbers))
        early = sum(any(t < 0 for t in r) for r in results)
        waits = sorted(r[-1] for r in results)
        print(f"{name:13s} answered mid-number {early}/{len(results)}   reply after the end: median {waits[len(waits) // 2]} s")


if __name__ == "__main__":
    asyncio.run(main())
