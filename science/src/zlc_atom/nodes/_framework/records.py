"""What the records behind a dataset say of how it was acquired.

A dataset is often read away from the run that acquired it: a scan collects a camera's frames, a derive
computes on them, a Region cuts one out. Their own records name no camera; the acquisition's does, and it
travels with the data as its ancestry (``Read.lineage``, nearest first).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping


def recorded_camera(publications: Iterable[Mapping[str, object]]) -> tuple[str, Mapping[str, object]]:
    """The camera whose frames these publications carry: its key, and its working point as recorded.

    ``publications`` are ``{key, run_record, event_record}`` as ``Read.lineage`` lists them, nearest first; the
    nearest that names a camera answers, ``("", {})`` when none does, and a working point nobody recorded is ``{}``.

    A run names its camera in ``named_devices`` and states the working point in ``device_snapshots``: its own, or
    each event's where a task drives several devices. The Calibration task's record states both by the
    camera's key (``request.camera_key``, ``actual_devices``).
    """

    for publication in publications:
        run = publication.get("run_record") or {}
        event = publication.get("event_record") or {}
        if "records" in event:  # a commit keeps each output's record under the output's name
            event = event["records"].get(str(publication["key"]["signal"]).rsplit("/", 1)[-1]) or {}
        facts = next((snapshots["camera"] for snapshots in (event.get("device_snapshots"), run.get("device_snapshots"))
                      if snapshots and snapshots.get("camera")), None)
        key = (run.get("named_devices") or {}).get("camera") or (run.get("request") or {}).get("camera_key") or ""
        if key or facts:
            return str(key), facts or (run.get("actual_devices") or {}).get(key) or {}
    return "", {}


__all__ = ["recorded_camera"]
