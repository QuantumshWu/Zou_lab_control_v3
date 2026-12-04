"""The Biaozhang PXIED01GXZ addressing card this bench can install, and how to find one.

A row names its card by the card's PCI location path (``addressing.location``): bus numbers
change with the hardware, so a row never keeps one.  The scan and each open ask Windows
where the cards are now (``pnp.query_cards``) and ``Card_Find`` which cards the DLL reaches.
"""

from __future__ import annotations

from typing import Any, Mapping

from zlc_atom.authoring import AuthoringField, AuthoringSchema
from zlc_atom.devices import discovered
from zlc_atom.devices.addressing.backend import card_bus, card_id_text
from zlc_atom.devices.addressing.card import ADDRESSING_OUTPUT
from zlc_atom.devices.addressing.editor import CONTROL_WINDOW, EDITOR_COMMANDS
from zlc_atom.devices.addressing.location import CardNotAtLocation, LocationUnavailable, PciCard, row_name
from zlc_atom.devices.addressing.schema import CLOCK_FIELDS, LOCATION_DESCRIPTION, opened_card, validate_card_values
from zlc_plugin import DeviceType, PhysicalOutput

MODEL = "Biaozhang PXIED01GXZ neutral-atom addressing card"

BIAOZHANG_PXIED01_SCHEMA = AuthoringSchema(
    (
        AuthoringField("dll_path", "str", "pxie.dll", "", required=True, file_filter="pxie.dll (pxie.dll)",
                       description="the 64-bit pxie.dll of the vendor's addressing build (mult_atom_ra_xz_v2_1_1_a)"),
        AuthoringField("location", "str", "Card location", "", blank_label="the only card found",
                       description=LOCATION_DESCRIPTION),
        *CLOCK_FIELDS,
    ),
    validator=validate_card_values,
)


def _library(path: str):
    from .driver import PxieLibrary

    return PxieLibrary(path)


def _pci_cards() -> tuple[PciCard, ...]:
    from .pnp import query_cards

    return query_cards()[0]


def _located(path: str, excluded: frozenset[str]) -> tuple[list[PciCard], list[PciCard], list[str]]:
    """(cards free to add, cards another row binds, why a card ``Card_Find`` lists is not offered): only a card both
    ``Card_Find`` lists and Windows places is offered."""

    from zlc_atom.devices.addressing.backend import AddressingCardError
    from .pnp import query_cards

    code, ids = _library(path).Card_Find()
    if code < 0:
        raise AddressingCardError("Card_Find", code)
    placed, unlocated = query_cards()
    by_id = {card.card_id: card for card in placed}
    bound = {item.split(":", 1)[1].lower() for item in excluded if item.lower().startswith("pxie:")}
    free, held, said = [], [], list(unlocated)
    for card_id in ids:
        card = by_id.get(card_id)
        if card is None:
            said.append(f"card {card_id_text(card_id)} (bus {card_bus(card_id)}) is not offered: Windows places no card "
                        "of the vendor's hardware id on that bus")
        elif card.location.lower() in bound:
            held.append(card)
        else:
            free.append(card)
    return free, held, said


def _named(cards: list[PciCard]) -> str:
    return "; ".join(card.said() for card in cards)


def _discover(excluded: frozenset[str] = frozenset()) -> tuple[tuple[dict[str, Any], ...], tuple[str, ...]]:
    """Every card ``Card_Find`` lists that Windows places, through the DLL in this type's vendor folder."""

    from zlc_atom.devices.vendor import resolve_vendor_file

    try:
        path = resolve_vendor_file(__file__, "pxie.dll", what="the addressing build's 64-bit pxie.dll")
    except FileNotFoundError as error:
        return (), (str(error),)
    try:
        free, held, said = _located(path, excluded)
    except LocationUnavailable as error:
        return (), (f"{error}; no card is offered, since a card is added by its location",)
    found = tuple(discovered(row_name(card.location),
                             BIAOZHANG_PXIED01_SCHEMA.project_values({"dll_path": path, "location": card.location}),
                             note=f"PCI bus {card.bus} (0x{card.card_id:06X}) · {card.location}")
                  for card in free)
    notes = tuple(said) + ((f"passed over {_named(held)}: bound",) if held else ())
    if len(free) > 1:
        # Card_Find answers every Biaozhang PXIe card behind the transfer card, whatever its firmware.
        notes += (f"Card_Find lists {len(free)} Biaozhang PXIe cards ({_named(free)}); the DLL cannot tell an addressing "
                  "card from the chassis' other Biaozhang cards (rearrangement, counter): add only the one that drives "
                  "the waveguide AOD",)
    return found, notes


def _resolve(values: Mapping[str, Any], excluded: frozenset[str]) -> dict[str, Any]:
    """A row without its card, on Init: the location of the one card found."""

    if values.get("location"):
        return {}
    free, held, said = _located(str(values["dll_path"]), excluded)
    passed = f" (passed over {_named(held)}: bound)" if held else ""
    if len(free) == 1:
        return {"found": {"location": free[0].location}, "note": f"addressing card at {free[0].location}{passed}"}
    if not free:
        from .diagnose import driver_diagnosis

        unplaced = f" ({'; '.join(said)})" if said else ""
        raise RuntimeError(f"no free addressing card is found{passed}{unplaced}.\n{driver_diagnosis()}")
    raise RuntimeError(f"{len(free)} cards are found: {_named(free)}{passed}; which one drives this row's waveguides "
                       "cannot be told from here: scan and add that one")


class CardOpenFailed(RuntimeError):
    """The card could not be opened; the message carries what Windows says of its driver and the vendor's tips."""


def _factory(key: str, values: Mapping[str, Any]):
    from zlc_atom.devices.addressing.backend import AddressingCardError

    try:
        return opened_card(_library(str(values["dll_path"])), values, _pci_cards, identity="biaozhang-pxied01:{location}",
                           model=MODEL)
    except (AddressingCardError, CardNotAtLocation, LocationUnavailable, OSError) as error:
        # Only a failure asks Windows: the driver check never runs on a card that opens.
        from .diagnose import driver_diagnosis

        raise CardOpenFailed(f"{error}\n{driver_diagnosis()}") from error


DEVICE_TYPES = (
    DeviceType(
        "addressing.biaozhang_pxied01",
        "addressing",
        BIAOZHANG_PXIED01_SCHEMA,
        ("addressing.tone",),
        factory=_factory,
        identity="biaozhang-pxied01:{location}",
        resources=("pxie:{location}",),
        label="Biaozhang addressing card",
        description=(
            "Biaozhang PXIED01GXZ neutral-atom addressing card over its pxie.dll (addressing firmware V2.1.x), named by "
            "its PCI location: two outputs of up to 64 tones each playing gates of imported shapes, compiled onto the "
            "card's segment sequences and played on the trigger inputs (AWG0 DIO7, AWG1 DIO8, both DIO6); edited in "
            "the addressing editor."
        ),
        # The vendor DLL: its addressing and rearrangement builds share one file name and their export names.
        isolated="the vendor's pxie.dll, whose addressing and rearrangement builds share one file name and export names",
        # Stop all switches both outputs off (AddressingCard.make_safe), even while a command holds the lane.
        physical_outputs=(PhysicalOutput(ADDRESSING_OUTPUT),),
        concurrent=("make_safe",),
        commands=EDITOR_COMMANDS,
        control_window=CONTROL_WINDOW,
        log_channels=("zlc_atom.devices.addressing",),
        discover=_discover,
        resolve=_resolve,
        sdk_modules=("pxie.dll", "WDAPI1020.dll"),
    ),
)

__all__ = ["BIAOZHANG_PXIED01_SCHEMA", "CardOpenFailed", "DEVICE_TYPES", "MODEL"]
