"""Which card a device row means: its physical place, never its bus number.

A PCI bus number is handed out at every start and changes when a card is added or taken
out or the BIOS numbers the slots again; two cards can swap numbers, and an id kept from
an earlier day would then open the other card.  A device row therefore keeps the card's
PCI location path (Windows' ``DEVPKEY_Device_LocationPaths``, e.g.
``PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(0800)#PCI(0000)``), which only the physical
connection decides.  Each open looks the path up in what Windows reports now, takes that
card's bus, device and function as this open's ``Card_Find`` id, and opens it only if
``Card_Find`` lists it; a path Windows does not report fails, naming every card it does
report, and no other card is ever opened.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re


@dataclass(frozen=True)
class PciCard:
    """One card as Windows reports it now."""

    location: str
    bus: int
    device: int
    function: int
    #: Windows' own words for its state ("OK", "Error", ...), for the operator.
    status: str = ""

    @property
    def card_id(self) -> int:
        """The id ``Card_Find`` gives this card (vendor DLL #1: bus << 16 | device << 8 | function)."""

        return (self.bus << 16) | (self.device << 8) | self.function

    def said(self) -> str:
        return f"bus {self.bus} at {self.location}" + (f" ({self.status})" if self.status and self.status != "OK" else "")


class LocationUnavailable(RuntimeError):
    """Windows could not be asked where the cards are (the query failed or did not answer in time)."""


class CardNotAtLocation(RuntimeError):
    """No card Windows reports is at a row's location."""


_LOCATION = re.compile(r"PCIROOT\(([0-9A-Fa-f]+)\)(#PCI\([0-9A-Fa-f]{4}\))+")


def check_location(text: object) -> str:
    """A PCI location path as Windows writes it, or a refusal saying what one looks like."""

    value = str(text or "").strip()
    if not _LOCATION.fullmatch(value):
        raise ValueError(f"a card's location is its PCI location path, such as PCIROOT(0)#PCI(1C04)#PCI(0000), "
                         f"as the hardware scan gives it; not {value!r}")
    return value


def row_name(location: str) -> str:
    """The device row a location is added as, and its saved configuration's file name: short, the same every time,
    from the location alone -- ``addressing_`` and the first six hex digits of the SHA-1 of the path as Windows
    writes it (upper case), e.g. ``PCIROOT(0)#PCI(1C04)#PCI(0000)#PCI(0800)#PCI(0000)`` -> ``addressing_44f8a8``.
    The whole path stays the row's ``location`` parameter, its identity and its resource."""

    return "addressing_" + hashlib.sha1(location.upper().encode("ascii")).hexdigest()[:6]


def described(cards: tuple[PciCard, ...]) -> str:
    return "; ".join(card.said() for card in cards) or "Windows reports no such card"


def locate(location: str, cards: tuple[PciCard, ...]) -> PciCard:
    """The card at ``location`` among ``cards`` (what Windows reports now)."""

    for card in cards:
        if card.location.upper() == location.upper():
            return card
    raise CardNotAtLocation(f"no card is at {location} now; the cards Windows reports: {described(cards)}. No other card "
                            "is opened: if the card was moved to another slot, scan again and add it there")


__all__ = ["CardNotAtLocation", "LocationUnavailable", "PciCard", "check_location", "described", "locate", "row_name"]
