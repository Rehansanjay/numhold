"""End-to-end check of livekit_numhold_audio inside a real LiveKit AgentSession.

    python eval/livekit_audio_session_check.py

Same setup as livekit_session_check.py, with LiveKit's audio turn detector. The
test audio is silence, so the model itself is replaced by one that always says
"finished" (0.9), the case where a caller is cut off.
"""
import asyncio
import sys
from unittest.mock import patch

from livekit_session_check import FIRST, PLAIN, actions_number, actions_plain, run  # sets sys.path

from livekit.agents import inference  # noqa: E402
from livekit.agents.voice import AgentSession  # noqa: E402

from livekit_numhold_audio import NumberHoldAudioTurnDetector  # noqa: E402
from tests.fake_session import FakeActions  # noqa: E402


class SaysFinished:
    def predict(self, pcm, turn_samples=None):
        return 0.9


def actions_never_finished() -> FakeActions:
    """The caller stops after five digits, then says something else."""
    a = FakeActions()
    a.add_user_speech(0.5, 3.0, FIRST, stt_delay=0.2)
    a.add_llm("Sorry, go on.", input=FIRST)
    a.add_tts(0.5, input="Sorry, go on.")
    a.add_user_speech(8.0, 9.5, PLAIN, stt_delay=0.2)
    a.add_llm("Sure, which booking?", input=PLAIN)
    a.add_tts(1.0, input="Sure, which booking?")
    return a


async def turns_with(actions, detector) -> list[str]:
    init = AgentSession.__init__

    def attached(self, *args, **kwargs):  # run() builds the session itself
        init(self, *args, **kwargs)
        if isinstance(detector, NumberHoldAudioTurnDetector):
            detector.attach(self)

    with patch.object(AgentSession, "__init__", attached):
        return await run(actions, detector)


async def main() -> None:
    held: list[str] = []
    with patch("livekit.agents.inference.eot.transports._EOT", SaysFinished):
        plain_det = await turns_with(actions_number(), inference.TurnDetector(version="v1-mini"))
        print("audio detector alone:", plain_det)
        hold = await turns_with(
            actions_number(), NumberHoldAudioTurnDetector(version="v1-mini", on_event=held.append))
        print("with the hold:", hold, "\n  events:", held)
        n_held = len(held)
        no_number = await turns_with(
            actions_plain(), NumberHoldAudioTurnDetector(version="v1-mini", on_event=held.append))
        print("no number, with the hold:", no_number, "\n  events:", held[n_held:])
        n_before = len(held)
        given_up = await turns_with(
            actions_never_finished(),
            NumberHoldAudioTurnDetector(version="v1-mini", on_event=held.append))
        print("number never finished, then another turn:", given_up, "\n  events:", held[n_before:])
    ok = (len(plain_det) == 2
          and len(hold) == 1 and "zero one" in hold[0] and "two three" in hold[0] and n_held > 0
          and no_number == [PLAIN] and n_before == n_held
          # the hold ends after max_delay, and the next turn is not held by the old number
          and given_up == [FIRST, PLAIN] and all(PLAIN not in e for e in held))
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())
