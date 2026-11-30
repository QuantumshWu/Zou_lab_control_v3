"""The Biaozhang PXIED01GXZ addressing card this bench can install, and how to find one."""

from __future__ import annotations

from typing import Any, Mapping

from zlc_atom.authoring import AuthoringField, AuthoringSchema
from zlc_atom.devices import discovered
from zlc_atom.devices.addressing.backend import card_bus, card_id_text, parse_card_id
from zlc_atom.devices.addressing.card import ADDRESSING_OUTPUT
from zlc_atom.devices.addressing.editor import CONTROL_WINDOW, EDITOR_COMMANDS
from zlc_atom.devices.addressing.schema import CARD_ID_FIELD, CLOCK_FIELDS, opened_card, validate_card_values
from zlc_plugin import DeviceType, PhysicalOutput

MODEL = "Biaozhang PXIED01GXZ neutral-atom addressing card"

BIAOZHANG_PXIED01_SCHEMA = AuthoringSchema(
    (
        AuthoringField("dll_path", "str", "pxie.dll", "", required=True, file_filter="pxie.dll (pxie.dll)",
                       description="the 64-bit pxie.dll of the vendor's addressing build (mult_atom_ra_xz_v2_1_1_a)"),
        CARD_ID_FIELD,
        *CLOCK_FIELDS,
    ),
    validator=validate_card_values,
)


def _library(path: str):
    from .driver import PxieLibrary

    return PxieLibrary(path)


def _found(path: str, excluded: frozenset[str]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(cards free to open, cards another row binds), as ``Card_Find`` lists them."""

    from zlc_atom.devices.addressing.backend import AddressingCardError

    code, ids = _library(path).Card_Find()
    if code < 0:
        raise AddressingCardError("Card_Find", code)
    bound = {item.split(":", 1)[1].lower() for item in excluded if item.lower().startswith("pxie:")}
    free = tuple(card for card in ids if card_id_text(card).lower() not in bound)
    return free, tuple(card for card in ids if card_id_text(card).lower() in bound)


def _named(cards: tuple[int, ...]) -> str:
    return ", ".join(f"{card_id_text(card)} (bus {card_bus(card)})" for card in cards)


def _discover(excluded: frozenset[str] = frozenset()) -> tuple[tuple[dict[str, Any], ...], tuple[str, ...]]:
    """Every addressing card ``Card_Find`` lists, through the DLL in this type's vendor folder."""

    from zlc_atom.devices.vendor import resolve_vendor_file

    try:
        path = resolve_vendor_file(__file__, "pxie.dll", what="the addressing build's 64-bit pxie.dll")
    except FileNotFoundError as error:
        return (), (str(error),)
    free, bound = _found(path, excluded)
    found = tuple(discovered(f"addressing_bus{card_bus(card)}",
                             BIAOZHANG_PXIED01_SCHEMA.project_values({"dll_path": path, "card_id": card_id_text(card)}))
                  for card in free)
    notes = (f"passed over {_named(bound)}: bound",) if bound else ()
    if len(free) > 1:
        # Card_Find answers every Biaozhang PXIe card behind the transfer card, whatever its firmware.
        notes += (f"Card_Find lists {len(free)} Biaozhang PXIe cards ({_named(free)}); the DLL cannot tell an addressing "
                  "card from the chassis' other Biaozhang cards (rearrangement, counter): add only the one that drives "
                  "the waveguide AOD",)
    return found, notes


def _resolve(values: Mapping[str, Any], excluded: frozenset[str]) -> dict[str, Any]:
    """A row without its card, on Init: the one card ``Card_Find`` lists; a typed id is written as the vendor writes it."""

    if values.get("card_id"):
        canonical = card_id_text(parse_card_id(values["card_id"]))
        return {"found": {"card_id": canonical}} if canonical != values["card_id"] else {}
    free, bound = _found(str(values["dll_path"]), excluded)
    passed = f" (passed over {_named(bound)}: bound)" if bound else ""
    if len(free) == 1:
        return {"found": {"card_id": card_id_text(free[0])}, "note": f"addressing card {_named(free)}{passed}"}
    if not free:
        from .diagnose import driver_diagnosis

        raise RuntimeError(f"Card_Find lists no free addressing card{passed}.\n{driver_diagnosis()}")
    raise RuntimeError(f"Card_Find lists {len(free)} cards: {_named(free)}{passed}; which one drives this row's waveguides "
                       "cannot be told from here: choose it in Init")


class CardOpenFailed(RuntimeError):
    """The card could not be opened; the message carries what Windows says of its driver and the vendor's tips."""


def _factory(key: str, values: Mapping[str, Any]):
    from zlc_atom.devices.addressing.backend import AddressingCardError

    try:
        return opened_card(_library(str(values["dll_path"])), key, values, identity="biaozhang-pxied01:{card_id}", model=MODEL)
    except (AddressingCardError, OSError) as error:
        # Only a failure asks Windows: the driver check never runs on a card that opens.
        from .diagnose import driver_diagnosis

        raise CardOpenFailed(f"{error}\n{driver_diagnosis()}") from error


DEVICE_TYPES = (
    DeviceType(
        "addressing.biaozhang_pxied01",
        "addressing",
        BIAOZHANG_PXIED01_SCHEMA,
        (),
        factory=_factory,
        identity="biaozhang-pxied01:{card_id}",
        resources=("pxie:{card_id}",),
        label="Biaozhang addressing card",
        description=(
            "Biaozhang PXIED01GXZ neutral-atom addressing card over its pxie.dll (addressing firmware V2.1.x): two "
            "outputs of up to 64 tones each playing gates of imported shapes, compiled onto the card's segment "
            "sequences and played on the trigger inputs (AWG0 DIO7, AWG1 DIO8, both DIO6); edited in the addressing editor."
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
