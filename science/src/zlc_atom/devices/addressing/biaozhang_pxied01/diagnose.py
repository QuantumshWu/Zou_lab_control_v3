"""What Windows says of the addressing card's driver, asked only when an open or a search fails.

The vendor's bridge-card tips (the user's notes, docs/devices/BIAOZHANG_ADDRESSING.md)
begin: check that Device Manager's system devices hold an ADLINK SMBus Controller and
that Jungo holds the right number of PXIe Cards.  That check is made here with what
Windows has (PowerShell's ``Get-PnpDevice``, the service and the System32 file): nothing
is installed, nothing is changed, and it runs only after a failure.

What the vendor's driver package installs (its ``pxie.inf``, ``windrvr6.inf`` and
``Setup.bat``, read as text): the card is PCI ``VEN_10EE&DEV_8025`` ("PXIe Card", class
Jungo, service ``WinDriver6``, ``windrvr6.sys``), and ``wdapi1020.dll`` is copied into
System32, where ``pxie.dll`` loads it from.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Callable

#: The vendor's tips, as the user wrote them (SPEC §6).
TIPS = (
    "记录标彰桥接卡使用 tips：\n"
    "1. 确认设备管理器的系统设备中是否有 ADLINK SMBus Controller，以及 jungo 中是否有正确数量的 PXIe Card。\n"
    "2. 双击 PXIe Card 确认 PCI 总线后的数字。\n"
    "3. 打开上位机根目录下的 config.ini，将 transfercard= 这一行中的一项改成上一步中确认的 PCI 总线数字，保存文件后关闭。\n"
    "4. 打开上位机，先点击机箱选择，选 transfercard，再点击板卡-打开。\n"
    "（v3：第 1 步即上面的诊断；第 2-3 步 v3 不需要，它直接用 Card_Find 的总线号；第 4 步是 Init 的打开与时钟同步。）"
)

#: The card's PCI identity in the vendor's pxie.inf.
CARD_HARDWARE_ID = "PCI\\VEN_10EE&DEV_8025"

_QUERY = r"""
$ErrorActionPreference = 'SilentlyContinue'
$devices = @(Get-PnpDevice -PresentOnly | Where-Object {
  $_.InstanceId -like 'PCI\VEN_10EE&DEV_8025*' -or $_.FriendlyName -like '*SMBus*' -or $_.Class -eq 'Jungo' })
$rows = @($devices | ForEach-Object { [pscustomobject]@{
  name = $_.FriendlyName; class = $_.Class; status = [string]$_.Status; id = $_.InstanceId; problem = [string]$_.Problem;
  location = (Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_LocationInfo).Data } })
$service = Get-Service -Name WinDriver6
[pscustomobject]@{ devices = $rows; service = if ($service) { [string]$service.Status } else { '' } } | ConvertTo-Json -Depth 4 -Compress
"""


def query_devices(run: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    """Present PnP devices that matter (the card, SMBus controllers, Jungo's class) and the WinDriver6 service."""

    shell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    answer = run([str(shell), "-NoProfile", "-NonInteractive", "-Command", _QUERY], capture_output=True, text=True,
                 timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    text = (answer.stdout or "").strip()
    if answer.returncode != 0 or not text:
        raise RuntimeError((answer.stderr or "").strip() or f"PowerShell answered {answer.returncode}")
    document = json.loads(text)
    devices = document.get("devices") or []
    return {"devices": [devices] if isinstance(devices, dict) else list(devices), "service": str(document.get("service") or "")}


def _bus(location: object) -> int | None:
    found = re.search(r"PCI bus (\d+)", str(location or ""), re.IGNORECASE)
    return int(found.group(1)) if found else None


def conclude(facts: dict[str, Any], wdapi_present: bool) -> list[str]:
    """What the facts say, one line each (the tips' step 1, then the driver's own files)."""

    devices = facts.get("devices") or []
    smbus = [item for item in devices if "smbus" in str(item.get("name") or "").lower()]
    adlink = [item for item in smbus if "adlink" in str(item.get("name") or "").lower()]
    cards = [item for item in devices if str(item.get("id") or "").upper().startswith(CARD_HARDWARE_ID)]
    lines = []
    if adlink:
        lines.append("ADLINK SMBus Controller: present" + "".join(f" ({item.get('status')})" for item in adlink[:1]))
    else:
        others = ", ".join(sorted({str(item.get("name")) for item in smbus})) or "none"
        lines.append(f"ADLINK SMBus Controller: NOT among the system devices (SMBus devices present: {others}) -- the "
                     "chassis bridge is not seen: check the bridge card and its cable, and power the chassis before the PC")
    if not cards:
        lines.append("PXIe Card (PCI VEN_10EE DEV_8025): none present -- the card is not seen on the PCI bus")
    for item in cards:
        bus = _bus(item.get("location"))
        where = f"bus {bus}" if bus is not None else str(item.get("location") or "bus unknown")
        state = str(item.get("status") or "?")
        trouble = str(item.get("problem") or "")
        said = f"PXIe Card at {where}: {state}, class {item.get('class') or 'none'}"
        if str(item.get("class") or "") != "Jungo":
            said += " -- its driver is not installed (run the vendor's driver setup, see the documentation)"
        elif state.upper() != "OK":
            said += f" -- Windows reports a problem ({trouble or 'unknown'}): disable and enable it in Device Manager, or restart"
        lines.append(said)
    if cards:
        lines.append(f"PXIe Cards under Jungo: {sum(str(item.get('class') or '') == 'Jungo' for item in cards)} of {len(cards)} seen "
                     "(compare with the number of cards in the chassis)")
    service = str(facts.get("service") or "")
    lines.append(f"WinDriver6 service: {service}" if service else "WinDriver6 service: not installed (the vendor's driver setup installs it)")
    lines.append("WDAPI1020.dll in System32: present" if wdapi_present else
                 "WDAPI1020.dll in System32: missing (the vendor's driver setup copies it there; pxie.dll cannot load without it)")
    return lines


def driver_diagnosis(query: Callable[[], dict[str, Any]] = query_devices) -> str:
    """The diagnosis and the vendor's tips, as an error message's tail."""

    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    try:
        lines = conclude(query(), (system32 / "WDAPI1020.dll").is_file())
        found = "Driver check (Windows' own device list):\n  " + "\n  ".join(lines)
    except Exception as error:  # noqa: BLE001 -- a diagnosis that cannot run is said, the failure stays the failure
        found = f"Driver check could not run ({type(error).__name__}: {error}); check Device Manager by hand"
    return f"{found}\n{TIPS}"


__all__ = ["CARD_HARDWARE_ID", "TIPS", "conclude", "driver_diagnosis", "query_devices"]
