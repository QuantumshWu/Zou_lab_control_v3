"""The three calls a task can make across the device-worker boundary for a temporary tone."""

from typing import Protocol, runtime_checkable


@runtime_checkable
class AddressingTone(Protocol):
    def begin_tone_scan(self, awg: int, tone_index: int, amplitude: int) -> str:
        """Reserve one output and silence its other tones. Return the session handle."""
        ...

    def set_scan_frequency(self, session: str, frequency_hz: int, amplitude: int | None = None) -> None:
        """Output the temporary tone at this frequency until the next step or cleanup; at ``amplitude`` (card
        code) from now on when one is given, else at the amplitude it had."""
        ...

    def end_tone_scan(self, session: str) -> None:
        """Restore the selected output unless Stop all has superseded the session."""
        ...
