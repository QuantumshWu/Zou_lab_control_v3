"""What Windows says of the addressing card's driver, asked only when an open or a search fails.

The vendor's bridge-card tips (the user's notes, docs/devices/BIAOZHANG_ADDRESSING.md)
begin: check that Device Manager's system devices hold an ADLINK SMBus Controller and
that Jungo holds the right number of PXIe Cards.  That check is made here with what
Windows has (PowerShell's ``Get-PnpDevice``, the service and the System32 file): nothing
is installed, nothing is changed, and it runs only after a failure.

Windows' answers are given as they are, beside what should be there: what the vendor's
driver package installs (its ``pxie.inf``, ``windrvr6.inf`` and ``Setup.bat``, read as text).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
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
#: What a computer whose driver is installed has.
INSTALLED = (f"With the vendor's driver installed the card ({CARD_HARDWARE_ID}) is a \"PXIe Card\" of class Jungo, the service WinDriver6 "
             "runs, and WDAPI1020.dll, which pxie.dll loads, is in System32.")

_QUERY = r"""
$ErrorActionPreference = 'Stop'
$devices = @(Get-PnpDevice -PresentOnly | Where-Object {
  $_.InstanceId -like 'PCI\VEN_10EE&DEV_8025*' -or $_.FriendlyName -like '*SMBus*' -or $_.Class -eq 'Jungo' })
$rows = @($devices | ForEach-Object { [pscustomobject]@{
  name = $_.FriendlyName; class = $_.Class; status = [string]$_.Status; id = $_.InstanceId; problem = [string]$_.Problem;
  location = (Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_LocationInfo).Data } })
$service = Get-Service | Where-Object Name -eq 'WinDriver6'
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


def told(facts: dict[str, Any], wdapi_present: bool) -> list[str]:
    """The facts as Windows gives them, a line each."""

    devices = facts.get("devices") or []
    return ["Present devices of the card's id, of SMBus and of class Jungo:",
            *("  " + " · ".join(f"{field} {item[field]}" for field in ("name", "class", "status", "problem", "location", "id") if item.get(field))
              for item in devices), *(() if devices else ("  none",)),
            f"Service WinDriver6: {facts.get('service') or 'none'}",
            f"WDAPI1020.dll in System32: {'present' if wdapi_present else 'none'}"]


def driver_diagnosis(query: Callable[[], dict[str, Any]] = query_devices) -> str:
    """What Windows says, what should be there and the vendor's tips, as an error message's tail."""

    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    try:
        found = "\n".join(told(query(), (system32 / "WDAPI1020.dll").is_file()))
    except Exception as error:  # noqa: BLE001 -- a diagnosis that cannot run is said, the failure stays the failure
        found = f"Windows could not be asked about its devices ({type(error).__name__}: {error}); look in Device Manager"
    return f"{found}\n{INSTALLED}\n{TIPS}"


__all__ = ["CARD_HARDWARE_ID", "TIPS", "driver_diagnosis", "query_devices", "told"]
