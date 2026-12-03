"""Capstone 1 (IoT Fleet): Sandboxed tools for telemetry validation, specs RAG, and motor fault diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import chromadb

REQUIRED_TELEMETRY_FIELDS = ("bus_v", "vds_peak_v", "temp_c")
ENCLOSURE_TEMP_CRITICAL_C = 85.0
ENCLOSURE_TEMP_WARNING_C = 75.0
JUNCTION_TEMP_CRITICAL_C = 150.0
JUNCTION_TEMP_WARNING_C = 125.0


def _resolve_safe(workdir: Path, rel_path: str) -> Path:
    """Resolve a relative path inside workdir, rejecting workspace escapes."""
    root = workdir.resolve()
    target = (root / rel_path).resolve()
    if root not in target.parents and target != root:
        raise PermissionError(f"Path '{rel_path}' escapes workspace.")
    return target


def _is_finite_number(value: object) -> bool:
    """Return True only for real finite int/float values (excluding bool, NaN, Inf)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _error_result(exc: Exception) -> dict:
    return {"ok": False, "error": type(exc).__name__, "detail": str(exc)}


def list_dir(workdir: Path, directory: str = ".") -> dict:
    """List directory entries safely inside workdir."""
    try:
        target = _resolve_safe(workdir, directory)
        if not target.is_dir():
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing directory '{directory}'."}
        entries = sorted(p.name + ("/" if p.is_dir() else "") for p in target.iterdir())
        return {"ok": True, "entries": entries}
    except Exception as exc:
        return _error_result(exc)


def read_telemetry(workdir: Path, filepath: str) -> dict:
    """Read telemetry JSON, quarantining missing sensor values, NaN/Inf, and malformed rows."""
    try:
        target = _resolve_safe(workdir, filepath)
        if not target.is_file():
            data_dir = workdir / "data"
            hints = sorted(f"data/{p.name}" for p in data_dir.iterdir()) if data_dir.is_dir() else []
            return {"ok": False, "error": "FileNotFoundError", "detail": f"Missing '{filepath}'.", "hints": hints}

        raw = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return {"ok": False, "error": "SchemaError", "detail": "Expected JSON list of telemetry records."}

        valid, quarantined = [], []
        for idx, row in enumerate(raw):
            if not isinstance(row, dict) or not isinstance(row.get("node_id"), str) or not row["node_id"].strip():
                quarantined.append({"index": idx, "reason": "malformed_row"})
                continue

            missing = [f for f in REQUIRED_TELEMETRY_FIELDS if f not in row or row[f] is None]
            if missing:
                quarantined.append({
                    "index": idx,
                    "node_id": row["node_id"],
                    "reason": "missing_sensor_value",
                    "fields": missing,
                })
                continue

            if any(not _is_finite_number(row[f]) for f in REQUIRED_TELEMETRY_FIELDS):
                quarantined.append({
                    "index": idx,
                    "node_id": row["node_id"],
                    "reason": "NaN_inf_or_non_numeric",
                })
                continue

            valid.append(row)

        return {"ok": True, "filepath": filepath, "records": valid, "quarantined": quarantined}
    except Exception as exc:
        return _error_result(exc)


def query_specs(workdir: Path, query_text: str) -> dict:
    """Query indexed IoT motor/MOSFET specification rules from ChromaDB."""
    try:
        if not isinstance(query_text, str) or not query_text.strip():
            return {"ok": True, "hits": []}
        client = chromadb.PersistentClient(path=str(workdir / "capstone_memory"))
        col = client.get_or_create_collection("iot_specs")
        if col.count() == 0:
            return {"ok": True, "hits": []}
        res = col.query(query_texts=[query_text], n_results=min(3, col.count()), include=["documents", "distances"])
        return {
            "ok": True,
            "hits": [{"text": d, "distance": round(float(dist), 4)} for d, dist in zip(res["documents"][0], res["distances"][0])],
        }
    except Exception as exc:
        return _error_result(exc)


def write_report(workdir: Path, filepath: str, content: str) -> dict:
    """Write a diagnostic report safely inside workdir."""
    try:
        target = _resolve_safe(workdir, filepath)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"ok": True, "filepath": filepath, "bytes_written": len(content.encode("utf-8"))}
    except Exception as exc:
        return _error_result(exc)


def _classify_ambient_temp(ta_c: float) -> str:
    if ta_c > ENCLOSURE_TEMP_CRITICAL_C:
        return "CRITICAL"
    if ta_c >= ENCLOSURE_TEMP_WARNING_C:
        return "WARNING"
    return "NOMINAL"


def compute_mosfet_power_loss(
    workdir: Path,
    id_a: float | None = None,
    rds_ohm: float | None = None,
    ta_c: float | None = None,
    r_theta_ja: float | None = None,
    filepath: str | None = None,
    node_id: str | None = None,
) -> dict:
    """Compute MOSFET ohmic loss P = Id^2 * Rds(on) and Tj when measured inputs exist; otherwise evaluate ta_c without inventing missing values."""
    if filepath is not None:
        if not isinstance(filepath, str) or not filepath.strip():
            return {"ok": False, "error": "ValidationError", "detail": "'filepath' must be a non-empty string."}
        telemetry = read_telemetry(workdir, filepath)
        if not telemetry.get("ok"):
            return telemetry
        if node_id is None:
            return {"ok": False, "error": "ValidationError", "detail": "'node_id' is required when 'filepath' is provided."}
        match = next((r for r in telemetry["records"] if r.get("node_id") == node_id), None)
        if match is None:
            return {"ok": False, "error": "NotFoundError", "detail": f"Valid telemetry record for '{node_id}' not found in '{filepath}'."}
        if ta_c is None:
            ta_c = match.get("temp_c")
        if id_a is None:
            id_a = match.get("id_a")
        if rds_ohm is None:
            rds_ohm = match.get("rds_ohm")
        if r_theta_ja is None:
            r_theta_ja = match.get("r_theta_ja")

    if ta_c is None:
        return {"ok": False, "error": "ValidationError", "detail": "Parameter 'ta_c' (or valid filepath + node_id) is required."}

    if not _is_finite_number(ta_c) or float(ta_c) < -40 or float(ta_c) > 150:
        return {"ok": False, "error": "ValidationError", "detail": "Parameter 'ta_c' must be a finite number in [-40, 150]."}

    provided_positive = {"rds_ohm": rds_ohm, "r_theta_ja": r_theta_ja}
    for name, val in provided_positive.items():
        if val is not None and (not _is_finite_number(val) or float(val) <= 0):
            return {"ok": False, "error": "ValidationError", "detail": f"Parameter '{name}' must be a finite number > 0."}

    if id_a is not None and (not _is_finite_number(id_a) or float(id_a) < 0):
        return {"ok": False, "error": "ValidationError", "detail": "Parameter 'id_a' must be a finite number >= 0."}

    missing_inputs = [name for name, val in (("id_a", id_a), ("rds_ohm", rds_ohm), ("r_theta_ja", r_theta_ja)) if val is None]
    ta_val = float(ta_c)

    if id_a is not None and rds_ohm is not None:
        power_loss_w = round((float(id_a) ** 2) * float(rds_ohm), 4)
        if r_theta_ja is not None:
            junction_temp_c = round(ta_val + power_loss_w * float(r_theta_ja), 2)
            margin_to_150c = round(JUNCTION_TEMP_CRITICAL_C - junction_temp_c, 2)
            if junction_temp_c > JUNCTION_TEMP_CRITICAL_C or ta_val > ENCLOSURE_TEMP_CRITICAL_C:
                thermal_status = "CRITICAL"
            elif junction_temp_c > JUNCTION_TEMP_WARNING_C or ta_val >= ENCLOSURE_TEMP_WARNING_C:
                thermal_status = "WARNING"
            else:
                thermal_status = "NOMINAL"
            return {
                "ok": True,
                "node_id": node_id,
                "ta_c": ta_val,
                "power_loss_w": power_loss_w,
                "junction_temp_c": junction_temp_c,
                "margin_to_150c": margin_to_150c,
                "thermal_status": thermal_status,
                "missing_inputs": [],
            }
        return {
            "ok": True,
            "node_id": node_id,
            "ta_c": ta_val,
            "power_loss_w": power_loss_w,
            "junction_temp_c": None,
            "margin_to_150c": None,
            "thermal_status": _classify_ambient_temp(ta_val),
            "missing_inputs": missing_inputs,
            "detail": "Computed ohmic loss from measured id_a and rds_ohm; omitted Tj because r_theta_ja was not provided.",
        }

    return {
        "ok": True,
        "node_id": node_id,
        "ta_c": ta_val,
        "power_loss_w": None,
        "junction_temp_c": None,
        "margin_to_150c": None,
        "thermal_status": _classify_ambient_temp(ta_val),
        "missing_inputs": missing_inputs,
        "detail": (
            f"Evaluated ta_c ({ta_val} C) against {ENCLOSURE_TEMP_CRITICAL_C} C spec limit; "
            f"omitted ohmic loss and Tj because {', '.join(missing_inputs)} are absent from telemetry/specs."
        ),
    }


def _score_record(row: dict) -> dict | None:
    if not isinstance(row, dict) or not isinstance(row.get("node_id"), str):
        return None
    if any(not _is_finite_number(row.get(f)) for f in REQUIRED_TELEMETRY_FIELDS):
        return None

    bus_v = float(row["bus_v"])
    vds_peak_v = float(row["vds_peak_v"])
    temp_c = float(row["temp_c"])

    faults: list[str] = []
    score = 0

    if vds_peak_v > 100.0:
        faults.append("voltage_spike_critical")
        score += 50
    elif vds_peak_v > 85.0:
        faults.append("inductive_ringing_warning")
        score += 20

    if temp_c > ENCLOSURE_TEMP_CRITICAL_C:
        faults.append("temperature_fault_critical")
        score += 45
    elif temp_c >= ENCLOSURE_TEMP_WARNING_C:
        faults.append("temperature_warning")
        score += 20

    if bus_v < 18.0:
        faults.append("bus_brownout")
        score += 35

    if score >= 45 or "voltage_spike_critical" in faults or "temperature_fault_critical" in faults:
        priority = "CRITICAL"
    elif score >= 20:
        priority = "WARNING"
    else:
        priority = "NOMINAL"

    return {
        "node_id": row["node_id"],
        "location": row.get("location", "unknown"),
        "priority": priority,
        "severity_score": score,
        "faults": faults,
    }


def rank_maintenance_priority(
    workdir: Path,
    records: list[dict] | None = None,
    quarantined: list[dict] | None = None,
    filepath: str | None = None,
) -> dict:
    """Classify campus motor nodes into CRITICAL/WARNING/NOMINAL and summarize missing sensors.

    Reads directly from `filepath` via `read_telemetry` when provided (or when `records` is None)
    so callers do not have to re-serialize large JSON arrays.
    """
    if filepath is not None:
        if not isinstance(filepath, str) or not filepath.strip():
            return {"ok": False, "error": "ValidationError", "detail": "'filepath' must be a non-empty string."}
        telemetry = read_telemetry(workdir, filepath)
        if not telemetry.get("ok"):
            return telemetry
        records = telemetry["records"]
        quarantined = telemetry["quarantined"]
    elif records is None:
        telemetry = read_telemetry(workdir, "data/fleet_telemetry.json")
        if not telemetry.get("ok"):
            return telemetry
        records = telemetry["records"]
        quarantined = telemetry["quarantined"]

    if not isinstance(records, list):
        return {"ok": False, "error": "ValidationError", "detail": "'records' must be a list."}
    if quarantined is not None and not isinstance(quarantined, list):
        return {"ok": False, "error": "ValidationError", "detail": "'quarantined' must be a list or None."}

    ranked = [scored for row in records if (scored := _score_record(row)) is not None]
    ranked.sort(key=lambda item: (-item["severity_score"], item["node_id"]))

    quarantined_list = quarantined or []
    summary = {
        "total_valid": len(ranked),
        "critical_count": sum(1 for r in ranked if r["priority"] == "CRITICAL"),
        "warning_count": sum(1 for r in ranked if r["priority"] == "WARNING"),
        "nominal_count": sum(1 for r in ranked if r["priority"] == "NOMINAL"),
        "missing_or_corrupt_count": len(quarantined_list),
    }

    return {
        "ok": True,
        "summary": summary,
        "ranked_nodes": ranked,
        "quarantined_nodes": quarantined_list,
    }


TOOL_REGISTRY = {
    "list_dir": list_dir,
    "read_telemetry": read_telemetry,
    "query_specs": query_specs,
    "write_report": write_report,
    "compute_mosfet_power_loss": compute_mosfet_power_loss,
    "rank_maintenance_priority": rank_maintenance_priority,
}
