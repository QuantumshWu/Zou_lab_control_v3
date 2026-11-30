"""The Init fields every addressing card shares, and the factory both the real and the virtual card open through."""

from __future__ import annotations

from typing import Any, Callable, Mapping

from zlc_atom.authoring import AuthoringChoice, AuthoringField

from .backend import PxieBackend
from .card import AddressingCard
from .config import TONE_MODES
from .location import PciCard, check_location, locate, row_name
from .store import ConfigStore

LOCATION_DESCRIPTION = ("the card's PCI location path, which only its slot decides (the hardware scan gives it); "
                        "its bus number is found at each open")
CLOCK_FIELDS = (
    AuthoringField("clock_mode", "choice", "Reference clock", "internal", required=True, segmented=True,
                   choices=(AuthoringChoice("internal", "Internal"), AuthoringChoice("external", "External (CLK input)"))),
    AuthoringField("clock_mhz", "choice", "Reference frequency", 125, required=True, segmented=True,
                   choices=(AuthoringChoice(125, "125 MHz"), AuthoringChoice(10, "10 MHz")),
                   description="internal: 125 MHz; external: the frequency fed to the front panel's CLK"),
    AuthoringField("tone_mode", "choice", "Tones", "2x64", required=True, segmented=True,
                   choices=tuple(AuthoringChoice(value, label) for value, (_code, _count, label) in TONE_MODES.items())),
)


def validate_card_values(values: Mapping[str, Any]) -> None:
    if values.get("location"):
        check_location(values["location"])
    if values.get("clock_mode") == "internal" and values.get("clock_mhz") != 125:
        raise ValueError("the internal reference clock is 125 MHz")


def opened_card(backend: PxieBackend, values: Mapping[str, Any], cards: Callable[[], tuple[PciCard, ...]], *,
                identity: str, model: str = "", store: ConfigStore | None = None) -> AddressingCard:
    """The card at the row's location, opened: Windows says where that card is now (``cards``), its bus, device and
    function give this open's ``Card_Find`` id, and the card's saved configuration (kept by location) is written back."""

    if not values.get("location"):
        raise ValueError("no card chosen: scan for the card and add it, or give its location in Init")
    location = check_location(values["location"])
    found = locate(location, cards())
    card = AddressingCard(backend, card_id=found.card_id, location=location, clock_mode=str(values["clock_mode"]),
                          clock_mhz=int(values["clock_mhz"]), tone_mode_name=str(values["tone_mode"]),
                          identity=identity.format(location=location), model=model,
                          store=ConfigStore.for_row(row_name(location)) if store is None else store)
    card.open()
    return card


__all__ = ["CLOCK_FIELDS", "LOCATION_DESCRIPTION", "opened_card", "validate_card_values"]
