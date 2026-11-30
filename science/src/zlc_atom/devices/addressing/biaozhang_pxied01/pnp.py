"""Where the Biaozhang cards are, as Windows reports them now (its own PnP information, read only).

One PowerShell query (``Get-PnpDevice``, ``Get-PnpDeviceProperty``) for every present PCI device
of the card's hardware id (the vendor's ``pxie.inf``, :data:`.diagnose.CARD_HARDWARE_ID`): its
location path (``DEVPKEY_Device_LocationPaths``, the ``PCIROOT(..)#PCI(..)`` one), its bus
(``DEVPKEY_Device_BusNumber``) and its device and function (``DEVPKEY_Device_Address``, device in the
high word, function in the low).  Nothing is installed or changed; the query has a time limit and
a failure is said as such, never as "no card".
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable

from ..location import LocationUnavailable, PciCard
from .diagnose import CARD_HARDWARE_ID

#: How long Windows is given to answer.
TIMEOUT_SECONDS = 20.0

_QUERY = r"""
$ErrorActionPreference = 'Stop'
$cards = @(Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | Where-Object { $_.InstanceId -like '%s*' })
$rows = @($cards | ForEach-Object {
  $properties = @(Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_LocationPaths, DEVPKEY_Device_BusNumber, DEVPKEY_Device_Address)
  [pscustomobject]@{
    id = $_.InstanceId; status = [string]$_.Status
    paths = @(($properties | Where-Object KeyName -eq 'DEVPKEY_Device_LocationPaths').Data)
    bus = ($properties | Where-Object KeyName -eq 'DEVPKEY_Device_BusNumber').Data
    address = ($properties | Where-Object KeyName -eq 'DEVPKEY_Device_Address').Data } })
ConvertTo-Json -InputObject $rows -Depth 4 -Compress
""" % CARD_HARDWARE_ID.replace("'", "''")


def parse_cards(document: object) -> tuple[tuple[PciCard, ...], tuple[str, ...]]:
    """The located cards of one query's answer, and why any present card could not be located."""

    rows = [document] if isinstance(document, dict) else list(document or [])
    cards, unlocated = [], []
    for row in rows:
        paths = row.get("paths") or []
        paths = [paths] if isinstance(paths, str) else list(paths)
        location = next((str(path) for path in paths if str(path).upper().startswith("PCIROOT(")), "")
        bus, address = row.get("bus"), row.get("address")
        if not location or not isinstance(bus, int) or not isinstance(address, int):
            unlocated.append(f"{row.get('id')}: Windows gives no PCI location path, bus or address for it")
            continue
        cards.append(PciCard(location, bus, (address >> 16) & 0xFFFF, address & 0xFFFF, str(row.get("status") or "")))
    return tuple(cards), tuple(unlocated)


def query_cards(run: Callable[..., Any] = subprocess.run) -> tuple[tuple[PciCard, ...], tuple[str, ...]]:
    """Every present card of the vendor's hardware id with its location, bus, device and function."""

    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    try:
        answer = run([str(shell), "-NoProfile", "-NonInteractive", "-Command", _QUERY], capture_output=True, text=True,
                     timeout=TIMEOUT_SECONDS, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired as error:
        raise LocationUnavailable(f"Windows did not say where the cards are within {TIMEOUT_SECONDS:g} s") from error
    except OSError as error:
        raise LocationUnavailable(f"Windows could not be asked where the cards are ({error})") from error
    text = (answer.stdout or "").strip()
    if answer.returncode != 0 or not text:
        reason = (answer.stderr or "").strip() or f"PowerShell answered {answer.returncode} and nothing else"
        raise LocationUnavailable(f"Windows could not say where the cards are: {reason}")
    try:
        return parse_cards(json.loads(text))
    except (ValueError, AttributeError) as error:
        raise LocationUnavailable(f"Windows' answer about the cards could not be read ({error}): {text[:200]}") from error


__all__ = ["TIMEOUT_SECONDS", "parse_cards", "query_cards"]
