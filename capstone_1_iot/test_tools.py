"""Capstone 1 (IoT Fleet): Test missing/corrupt sensors, path safety, custom tools, and memory speedup."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from capstone_1_iot.agent import run_agent
from capstone_1_iot.ingest import ingest_domain_kb
from capstone_1_iot.tools import (
    compute_mosfet_power_loss,
    list_dir,
    query_specs,
    rank_maintenance_priority,
    read_telemetry,
    write_report,
)


def test_iot_tools_handle_missing_and_corrupt(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "bad.json").write_text('[{"node_id": "N1", "bus_v": "NaN", "vds_peak_v": 50, "temp_c": 40}]', encoding="utf-8")
    miss = read_telemetry(tmp_path, "nope.json")
    assert miss["ok"] is False and miss["hints"] == ["data/bad.json"]

    res = read_telemetry(tmp_path, "data/bad.json")
    assert res["ok"] is True and len(res["quarantined"]) == 1 and len(res["records"]) == 0
    assert list_dir(tmp_path, "data")["ok"] is True


def test_iot_tools_hardening_missing_keys_inf_schema_and_path_escape(tmp_path: Path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Wrong root JSON type (dict instead of list)
    (data_dir / "wrong_root.json").write_text('{"node_id": "N1"}', encoding="utf-8")
    wrong = read_telemetry(tmp_path, "data/wrong_root.json")
    assert wrong["ok"] is False and wrong["error"] == "SchemaError"

    # Missing sensor key, null, bool, and Inf must all be quarantined
    mixed_rows = [
        {"node_id": "N-MISS-KEY", "bus_v": 24.0, "temp_c": 45.0},
        {"node_id": "N-NULL", "bus_v": 24.0, "vds_peak_v": 50.0, "temp_c": None},
        {"node_id": "N-BOOL", "bus_v": True, "vds_peak_v": 50.0, "temp_c": 45.0},
        {"node_id": "N-INF", "bus_v": 24.0, "vds_peak_v": "Infinity", "temp_c": 45.0},
        {"node_id": "N-OK", "bus_v": 24.1, "vds_peak_v": 48.0, "temp_c": 44.0},
    ]
    (data_dir / "mixed.json").write_text(json.dumps(mixed_rows), encoding="utf-8")
    res = read_telemetry(tmp_path, "data/mixed.json")
    assert res["ok"] is True
    assert [r["node_id"] for r in res["records"]] == ["N-OK"]
    assert len(res["quarantined"]) == 4
    reasons = {q["node_id"]: q["reason"] for q in res["quarantined"]}
    assert reasons["N-MISS-KEY"] == "missing_sensor_value"
    assert reasons["N-NULL"] == "missing_sensor_value"
    assert reasons["N-BOOL"] == "NaN_inf_or_non_numeric"
    assert reasons["N-INF"] == "NaN_inf_or_non_numeric"

    # Path traversal blocked across all file tools
    assert read_telemetry(tmp_path, "../../.env")["error"] == "PermissionError"
    assert list_dir(tmp_path, "../../")["error"] == "PermissionError"
    assert write_report(tmp_path, "../../escape.txt", "nope")["error"] == "PermissionError"


def test_compute_mosfet_power_loss_nominal_invalid_and_telemetry_lookup(tmp_path: Path):
    ok = compute_mosfet_power_loss(tmp_path, id_a=10.0, rds_ohm=0.044, ta_c=50.0, r_theta_ja=10.0)
    assert ok["ok"] is True
    assert ok["power_loss_w"] == 4.4
    assert ok["junction_temp_c"] == 94.0
    assert ok["thermal_status"] == "NOMINAL"

    hot = compute_mosfet_power_loss(tmp_path, id_a=15.0, rds_ohm=0.05, ta_c=80.0, r_theta_ja=10.0)
    assert hot["ok"] is True and hot["thermal_status"] == "CRITICAL"

    assert compute_mosfet_power_loss(tmp_path, id_a=-1.0, rds_ohm=0.04, ta_c=30.0)["ok"] is False
    assert compute_mosfet_power_loss(tmp_path, id_a=math.nan, rds_ohm=0.04, ta_c=30.0)["ok"] is False
    assert compute_mosfet_power_loss(tmp_path, id_a=math.inf, rds_ohm=0.04, ta_c=30.0)["ok"] is False

    # Looking up a real node without measured id_a/rds_ohm evaluates ta_c without inventing missing values
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    node2 = compute_mosfet_power_loss(tmp_path, filepath="data/fleet_telemetry.json", node_id="NODE-02")
    assert node2["ok"] is True
    assert node2["ta_c"] == 94.8
    assert node2["thermal_status"] == "CRITICAL"
    assert node2["power_loss_w"] is None
    assert node2["junction_temp_c"] is None
    assert node2["missing_inputs"] == ["id_a", "rds_ohm", "r_theta_ja"]


def test_rank_maintenance_priority_classifies_records_and_reads_filepath(tmp_path: Path):
    records = [
        {"node_id": "NODE-OK", "location": "Pump", "bus_v": 24.0, "vds_peak_v": 45.0, "temp_c": 44.0},
        {"node_id": "NODE-WARN", "location": "HVAC", "bus_v": 24.0, "vds_peak_v": 90.0, "temp_c": 78.0},
        {"node_id": "NODE-CRIT", "location": "Chiller", "bus_v": 16.0, "vds_peak_v": 112.0, "temp_c": 94.0},
    ]
    quarantined = [{"index": 3, "node_id": "NODE-MISS", "reason": "missing_sensor_value", "fields": ["temp_c"]}]

    res = rank_maintenance_priority(tmp_path, records, quarantined=quarantined)
    assert res["ok"] is True
    assert res["summary"] == {
        "total_valid": 3,
        "critical_count": 1,
        "warning_count": 1,
        "nominal_count": 1,
        "missing_or_corrupt_count": 1,
    }
    assert res["ranked_nodes"][0]["node_id"] == "NODE-CRIT"
    assert res["ranked_nodes"][0]["priority"] == "CRITICAL"
    assert "voltage_spike_critical" in res["ranked_nodes"][0]["faults"]
    assert "temperature_fault_critical" in res["ranked_nodes"][0]["faults"]
    assert "bus_brownout" in res["ranked_nodes"][0]["faults"]
    assert rank_maintenance_priority(tmp_path, "not-a-list")["ok"] is False

    # Reading directly from filepath processes all 11 valid + 3 quarantined records
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    full = rank_maintenance_priority(tmp_path, filepath="data/fleet_telemetry.json")
    assert full["ok"] is True
    assert full["summary"] == {
        "total_valid": 11,
        "critical_count": 5,
        "warning_count": 2,
        "nominal_count": 4,
        "missing_or_corrupt_count": 3,
    }
    assert len(full["ranked_nodes"]) == 11
    assert [q["node_id"] for q in full["quarantined_nodes"]] == ["NODE-11", "NODE-12", "NODE-13"]


def test_ingest_indexes_both_spec_docs(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    count = ingest_domain_kb(tmp_path / "data", tmp_path / "capstone_memory")
    assert count >= 8
    hits = query_specs(tmp_path, "missing sensor quarantine policy")
    assert hits["ok"] is True and len(hits["hits"]) >= 1


def test_iot_agent_self_heal_and_recall(tmp_path: Path):
    shutil.copytree(Path(__file__).resolve().parent / "data", tmp_path / "data")
    goal1 = "Diagnose IoT fleet overvoltage and thermal anomalies."
    r1 = run_agent(goal1, workdir=tmp_path, mock_llm=True)
    trace1 = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row["status"] == "error" for row in trace1)
    assert any(row["status"] == "recovered" for row in trace1)
    assert any(row["tool"] == "compute_mosfet_power_loss" and row["observation"]["ok"] for row in trace1)

    rank_obs = next(row["observation"] for row in trace1 if row["tool"] == "rank_maintenance_priority")
    assert rank_obs["summary"]["total_valid"] == 11
    assert rank_obs["summary"]["missing_or_corrupt_count"] == 3

    report_text = (tmp_path / "out" / "iot_report.md").read_text(encoding="utf-8")
    assert "Valid Nodes Analyzed**: 11" in report_text
    assert "Quarantined Missing/Corrupt Rows**: 3" in report_text
    for expected_node in ("NODE-02", "NODE-04", "NODE-06", "NODE-07", "NODE-09", "NODE-11", "NODE-12", "NODE-13"):
        assert expected_node in report_text

    # Rephrased goal should still recall Run 1 lesson and finish in fewer steps
    goal2 = "Check campus motor voltage spikes, missing sensors, and temperature faults."
    r2 = run_agent(goal2, workdir=tmp_path, mock_llm=True)
    assert r2["recalled"] >= 1
    assert r2["steps"] < r1["steps"]
