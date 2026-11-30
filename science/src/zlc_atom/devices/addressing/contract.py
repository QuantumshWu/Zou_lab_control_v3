"""The addressing card contract: what a run, Stop all and the run record ask of any addressing card."""

from __future__ import annotations

from typing import Mapping, Protocol, runtime_checkable

#: The physical output Stop all makes safe: both outputs all off.
ADDRESSING_OUTPUT = "addressing"


@runtime_checkable
class AddressingCardContract(Protocol):
    """The device surface of one addressing card (capability ``addressing.card``)."""

    @property
    def identity(self) -> str: ...

    def ensure_armed(self) -> Mapping[str, object]:
        """The saved configuration on the card and each output with a sequence waiting for its trigger;
        written again only when the card does not hold it so.  Answers ``{"rewritten": bool, "digest": str}``."""

    def make_safe(self, output: str) -> None:
        """Stop all: both outputs' sequences stopped and cleared, every amplitude 0."""

    def snapshot(self) -> Mapping[str, object]:
        """The configuration a run used (its identifier and summary) and the card's state, once per run."""

    def close(self) -> None: ...


__all__ = ["ADDRESSING_OUTPUT", "AddressingCardContract"]
