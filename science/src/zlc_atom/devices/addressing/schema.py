"""The Init fields every addressing card shares, and the factory both the real and the virtual card open through."""

from __future__ import annotations

from typing import Any, Mapping

from zlc_atom.authoring import AuthoringChoice, AuthoringField

from .backend import PxieBackend, card_id_text, parse_card_id
from .card import AddressingCard
from .config import TONE_MODES
from .store import ConfigStore

CARD_ID_FIELD = AuthoringField(
    "card_id", "str", "Card", "", blank_label="the only card found",
    description="Card_Find's id, bus << 16 | device << 8 | function: 0x170000 is PCI bus 23",
)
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
    if values.get("card_id"):
        parse_card_id(values["card_id"])
    if values.get("clock_mode") == "internal" and values.get("clock_mhz") != 125:
        raise ValueError("the internal reference clock is 125 MHz")


def opened_card(backend: PxieBackend, key: str, values: Mapping[str, Any], *, identity: str, model: str = "",
                store: ConfigStore | None = None) -> AddressingCard:
    """One card opened with an Init row's values (a blank card id is resolved before this), its saved
    configuration (the row's, :class:`~.store.ConfigStore`) written back."""

    if not values.get("card_id"):
        raise ValueError("no card chosen: choose one of the cards found in Init")
    card_id = parse_card_id(values["card_id"])
    card = AddressingCard(backend, card_id=card_id, clock_mode=str(values["clock_mode"]), clock_mhz=int(values["clock_mhz"]),
                          tone_mode_name=str(values["tone_mode"]), identity=identity.format(card_id=card_id_text(card_id)),
                          model=model, store=ConfigStore.for_row(key) if store is None else store)
    card.open()
    return card


__all__ = ["CARD_ID_FIELD", "CLOCK_FIELDS", "opened_card", "validate_card_values"]
