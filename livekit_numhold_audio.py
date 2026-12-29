"""numhold for LiveKit's audio turn detector (inference.TurnDetector, v1 and v1-mini).

    from livekit_numhold_audio import NumberHoldAudioTurnDetector

    detector = NumberHoldAudioTurnDetector()  # same arguments as inference.TurnDetector
    session = AgentSession(
        ...,
        turn_handling={"turn_detection": detector},
    )
    detector.attach(session)  # before session.start()

The audio detector listens to how the caller sounds and never sees the words, so
the hold reads the live transcript from the session. If a number is clearly still
coming, LiveKit waits `max_delay` instead of `min_delay`, and the caller carrying
on cancels the wait as usual. Otherwise the detector decides, unchanged.

It needs an STT in the session. For the older text detectors (MultilingualModel,
EnglishModel) use livekit_numhold.py. Tested with livekit-agents 1.9.7.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

from livekit.agents import AgentSession, inference

from livekit_numhold import _texts
from numhold import number_in_progress

logger = logging.getLogger("numhold")

# Above any probability, so LiveKit always reads the prediction as "not finished".
HOLD_THRESHOLD = 1.01


class NumberHoldAudioTurnDetector(inference.TurnDetector):
    """LiveKit's audio turn detector, holding while a number is clearly unfinished."""

    def __init__(self, *, on_event: Callable[[str], None] | None = None, **kwargs):
        super().__init__(**kwargs)
        self._on_event = on_event or (lambda msg: None)
        self._session: AgentSession | None = None
        self._final: list[str] = []
        self._interim = ""

    def attach(self, session: AgentSession) -> None:
        """Follow this session's transcript. Call it once, before session.start()."""
        if self._session is not None:
            raise RuntimeError("already attached; use one detector per session")
        self._session = session
        session.on("user_input_transcribed", self._on_transcript)

    def _on_transcript(self, ev) -> None:
        if ev.is_final:
            self._final.append(ev.transcript)
            self._interim = ""
        else:
            self._interim = ev.transcript

    def _forget_turn(self) -> None:
        self._final.clear()
        self._interim = ""

    def _holds(self) -> bool:
        if self._session is None:
            return False
        ctx = self._session.history.copy()
        current = " ".join(t for t in (*self._final, self._interim) if t)
        if current:
            ctx.add_message(role="user", content=current)
        said, asked = _texts(ctx)
        hold, why = number_in_progress(said, asked)
        if hold:
            self._on_event(f"HOLD ({why}) at {said!r}")
        return hold

    def stream(self, **kwargs):
        if self._session is None:
            logger.warning("numhold is off: call attach(session) before session.start()")
        stream = super().stream(**kwargs)
        threshold, flush = stream.unlikely_threshold, stream.flush

        # LiveKit asks for the threshold after each prediction, right before it picks the delay.
        async def unlikely_threshold(language):
            return HOLD_THRESHOLD if self._holds() else await threshold(language)

        # LiveKit flushes when the turn is committed or cleared.
        def flush_turn(reason=None):
            self._forget_turn()
            flush(reason=reason)

        stream.unlikely_threshold = unlikely_threshold
        stream.flush = flush_turn
        return stream
