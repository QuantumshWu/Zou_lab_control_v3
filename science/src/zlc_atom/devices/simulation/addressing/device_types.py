"""The virtual addressing card this bench can install: the real card's code over an in-memory card."""

from __future__ import annotations

from typing import Any, Mapping

from zlc_atom.authoring import AuthoringChoice, AuthoringField, AuthoringSchema
from zlc_atom.devices.addressing.contract import ADDRESSING_OUTPUT
from zlc_atom.devices.addressing.editor import CONTROL_WINDOW, EDITOR_COMMANDS
from zlc_atom.devices.addressing.schema import CLOCK_FIELDS, opened_card, validate_card_values
from zlc_atom.devices.addressing.backend import card_id_text
from zlc_plugin import DeviceType, PhysicalOutput

from .backend import VIRTUAL_CARDS, InMemoryPxie

VIRTUAL_ADDRESSING_SCHEMA = AuthoringSchema(
    (
        AuthoringField("card_id", "choice", "Card", card_id_text(VIRTUAL_CARDS[0]), required=True,
                       choices=tuple(AuthoringChoice(card_id_text(card), f"{card_id_text(card)} (bus {card >> 16})")
                                     for card in VIRTUAL_CARDS)),
        *CLOCK_FIELDS,
    ),
    validator=validate_card_values,
)


def _factory(key: str, values: Mapping[str, Any]):
    return opened_card(InMemoryPxie(), key, values, identity="virtual-addressing:" + key, model="Virtual addressing card")


DEVICE_TYPES = (
    DeviceType(
        "addressing.virtual",
        "addressing",
        VIRTUAL_ADDRESSING_SCHEMA,
        ("addressing.card",),
        factory=_factory,
        label="Virtual addressing card",
        description=(
            "The Biaozhang addressing card's driver over an in-memory card: two outputs of up to 64 tones, "
            "playing gates of imported shapes on their trigger, edited in the addressing editor."
        ),
        # Stop all switches both outputs off (AddressingCard.make_safe), even while a command holds the lane.
        physical_outputs=(PhysicalOutput(ADDRESSING_OUTPUT),),
        concurrent=("make_safe",),
        commands=EDITOR_COMMANDS,
        control_window=CONTROL_WINDOW,
        log_channels=("zlc_atom.devices.addressing",),
    ),
)

__all__ = ["DEVICE_TYPES", "VIRTUAL_ADDRESSING_SCHEMA"]
