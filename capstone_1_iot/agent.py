"""Capstone 1 (IoT Fleet): ReAct loop that detects voltage spikes, missing sensors, and thermal faults."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
import requests
from dotenv import load_dotenv

try:
    from .ingest import ingest_domain_kb
    from .memory import EpisodicMemory
    from .tools import TOOL_REGISTRY
except ImportError:
    from ingest import ingest_domain_kb
    from memory import EpisodicMemory
    from tools import TOOL_REGISTRY

DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"


def _compact_obs_for_llm(obs: dict, max_items: int = 15) -> dict:
    """Keep oversized lists compact in Groq prompts while preserving fault summary."""
    compact = dict(obs)
    if isinstance(compact.get("records"), list) and len(compact["records"]) > max_items:
        compact["total_records"] = len(compact["records"])
        compact["records"] = compact["records"][:max_items]
        compact["records_truncated"] = True
    if isinstance(compact.get("ranked_nodes"), list) and len(compact["ranked_nodes"]) > max_items:
        compact["ranked_nodes"] = compact["ranked_nodes"][:max_items]
        compact["ranked_truncated"] = True
    return compact


def _llm_decide(goal: str, trace: list[dict], precedents: list[dict]) -> dict:
    load_dotenv()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or key == "gsk_replace_with_your_real_key":
        raise RuntimeError("Missing GROQ_API_KEY; use --mock-llm offline.")
    model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
    compact_trace = [
        {**row, "observation": _compact_obs_for_llm(row.get("observation", {}))}
        for row in trace[-5:]
    ]
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Output ONLY a single raw JSON object starting with '{' and ending with '}'. "
                    "Never write text outside JSON. "
                    'Schema: {"thought": "...", "tool": "list_dir|read_telemetry|query_specs|rank_maintenance_priority|compute_mosfet_power_loss|write_report|FINAL_ANSWER", "args": {...}}. '
                    "Tools: list_dir(directory), read_telemetry(filepath), query_specs(query_text), "
                    "rank_maintenance_priority(filepath), compute_mosfet_power_loss(filepath, node_id), "
                    "write_report(filepath, content), FINAL_ANSWER(). "
                    "Always pass filepath (e.g. 'data/fleet_telemetry.json') to rank_maintenance_priority instead of copying records arrays. "
                    "Call compute_mosfet_power_loss(filepath, node_id) for top critical/thermal node(s). "
                    "Do NOT invent unmeasured id_a, rds_ohm, r_theta_ja, or spec limits; state only exact counts and values from tool outputs. "
                    "Use relative workspace paths (e.g. 'data', 'out/iot_report.md') and keep report under 220 words."
                ),
            },
            {"role": "user", "content": json.dumps({"goal": goal, "precedents": precedents, "trace": compact_trace})},
        ],
        "temperature": 0.1,
        "max_tokens": 750,
        "response_format": {"type": "json_object"},
    }
    if "qwen" in model.lower():
        payload["reasoning_effort"] = "none"
    resp = None
    for attempt in range(4):
        req_body = dict(payload)
        if attempt >= 1 and resp is not None and resp.status_code == 400:
            req_body["messages"] = payload["messages"] + [
                {"role": "user", "content": "Return ONLY a valid JSON object starting with '{'. No prose."}
            ]
            req_body["max_tokens"] = 900
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=req_body,
            timeout=30,
        )
        if resp.status_code not in (400, 429) or attempt == 3:
            break
        wait_s = min(float(resp.headers.get("Retry-After", 4 * (attempt + 1))), 25.0) if resp.status_code == 429 else 1.0
        time.sleep(wait_s)
    resp.raise_for_status()
    raw = resp.json()["choices"][0]["message"]["content"].strip()
    start, end = raw.find("{"), raw.rfind("}")
    return json.loads(raw[start : end + 1] if start != -1 and end > start else raw)


def _mock_decide(step: int, trace: list[dict], precedents: list[dict], telemetry_rel: str) -> dict:
    warm = any("fleet_telemetry" in p["lesson"] or "data/" in p["lesson"] for p in precedents)
    last_obs = trace[-1]["observation"] if trace else {}

    if warm and step == 1:
        return {"thought": "Recalled AAR precedent: read data telemetry directly.", "tool": "read_telemetry", "args": {"filepath": telemetry_rel}}
    if not warm:
        if step == 1:
            return {"thought": "Try default telemetry filename.", "tool": "read_telemetry", "args": {"filepath": "missing_fleet.json"}}
        if step == 2 and not last_obs.get("ok"):
            return {"thought": "Recover from FileNotFoundError by listing data/.", "tool": "list_dir", "args": {"directory": "data"}}
        if step == 3:
            entries = [e for e in last_obs.get("entries", []) if e.endswith(".json")]
            target = telemetry_rel if (telemetry_rel != "data/fleet_telemetry.json") else f"data/{entries[0]}" if entries else telemetry_rel
            return {"thought": f"Inspect discovered file {target}.", "tool": "read_telemetry", "args": {"filepath": target}}

    read_step = next((r for r in reversed(trace) if r["tool"] == "read_telemetry" and r["observation"].get("ok")), None)
    resolved_filepath = read_step["args"].get("filepath", telemetry_rel) if read_step else telemetry_rel

    if not warm and not any(r["tool"] == "query_specs" for r in trace):
        return {"thought": "Check motor voltage spike and thermal limits from Chroma specs.", "tool": "query_specs", "args": {"query_text": "voltage spike thermal missing sensor"}}

    if not any(r["tool"] == "rank_maintenance_priority" and r["observation"].get("ok") for r in trace):
        return {
            "thought": "Rank all valid and quarantined campus motor nodes directly from telemetry filepath.",
            "tool": "rank_maintenance_priority",
            "args": {"filepath": resolved_filepath},
        }

    rank_step = next((r["observation"] for r in reversed(trace) if r["tool"] == "rank_maintenance_priority" and r["observation"].get("ok")), {})
    ranked = rank_step.get("ranked_nodes", [])
    quarantined = rank_step.get("quarantined_nodes", [])
    summary = rank_step.get("summary", {})

    if ranked and not any(r["tool"] == "compute_mosfet_power_loss" and r["observation"].get("ok") for r in trace):
        thermal_target = next(
            (n["node_id"] for n in ranked if any("temperature" in f for f in n.get("faults", []))),
            ranked[0]["node_id"],
        )
        return {
            "thought": f"Evaluate thermal spec margin for critical/thermal node {thermal_target} using available telemetry.",
            "tool": "compute_mosfet_power_loss",
            "args": {"filepath": resolved_filepath, "node_id": thermal_target},
        }

    thermal_step = next((r["observation"] for r in reversed(trace) if r["tool"] == "compute_mosfet_power_loss" and r["observation"].get("ok")), None)
    critical = [f"{n['node_id']} ({', '.join(n['faults'])})" for n in ranked if n["priority"] == "CRITICAL"]
    warnings = [f"{n['node_id']} ({', '.join(n['faults'])})" for n in ranked if n["priority"] == "WARNING"]
    missing = [f"{q.get('node_id', 'unknown')}: {q.get('reason')}" for q in quarantined]

    thermal_line = (
        f"- **Thermal Check ({thermal_step['node_id']})**: {thermal_step['thermal_status']} at {thermal_step['ta_c']} C "
        f"(power_loss_w={thermal_step['power_loss_w']})\n"
        if thermal_step
        else ""
    )

    report = (
        "# Campus IoT Motor Fault Diagnosis Report\n\n"
        f"- **Valid Nodes Analyzed**: {summary.get('total_valid', len(ranked))}\n"
        f"- **Nominal Nodes**: {summary.get('nominal_count', 0)}\n"
        f"- **Quarantined Missing/Corrupt Rows**: {summary.get('missing_or_corrupt_count', len(quarantined))} ({'; '.join(missing) if missing else 'None'})\n"
        f"- **CRITICAL Nodes ({summary.get('critical_count', len(critical))})**: {'; '.join(critical) if critical else 'None'}\n"
        f"- **WARNING Nodes ({summary.get('warning_count', len(warnings))})**: {'; '.join(warnings) if warnings else 'None'}\n"
        f"{thermal_line}"
    )
    return {"thought": "Generate final IoT diagnostic Markdown report.", "tool": "write_report", "args": {"filepath": "out/iot_report.md", "content": report}}


def _distill_aar(trace: list[dict], fallback_rel: str) -> str:
    """Create a concise one-sentence AAR lesson from the executed trace."""
    read_step = next((r for r in reversed(trace) if r["tool"] == "read_telemetry" and r["observation"].get("ok")), None)
    resolved_path = read_step["args"].get("filepath", fallback_rel) if read_step else fallback_rel
    had_recovery = any(r["status"] == "recovered" for r in trace)
    prefix = "Skip missing root probes and open" if had_recovery else "Open"
    return (
        f"{prefix} '{resolved_path}' directly, call rank_maintenance_priority(filepath='{resolved_path}') "
        "and compute_mosfet_power_loss for thermal/critical nodes, then write out/iot_report.md."
    )


def run_agent(
    goal: str,
    workdir: Path | None = None,
    db_dir: Path | None = None,
    telemetry_rel: str = "data/fleet_telemetry.json",
    max_steps: int = 10,
    mock_llm: bool = False,
) -> dict:
    workdir = workdir or Path(__file__).resolve().parent
    db_dir = db_dir or (workdir / "capstone_memory")
    ingest_domain_kb(workdir / "data", db_dir)
    mem = EpisodicMemory(db_dir)
    precedents = mem.recall(goal)

    trace: list[dict] = []
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        decision = _mock_decide(step, trace, precedents, telemetry_rel) if mock_llm else _llm_decide(goal, trace, precedents)
        tool = decision["tool"]
        args = decision.get("args", {})
        if tool == "FINAL_ANSWER":
            break
        fn = TOOL_REGISTRY.get(tool)
        if fn is None:
            obs = {"ok": False, "error": "UnknownTool"}
        else:
            try:
                obs = fn(workdir, **args)
            except Exception as exc:
                obs = {"ok": False, "error": type(exc).__name__, "detail": str(exc)}
        status = "ok" if obs.get("ok") else "error"
        if status == "ok" and any(e["status"] == "error" for e in trace):
            status = "recovered"
        trace.append({
            "step": step,
            "thought": decision.get("thought", ""),
            "tool": tool,
            "args": args,
            "status": status,
            "observation": obs,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
        })
        if tool == "write_report" and obs.get("ok"):
            break

    trace_path = workdir / "trace.jsonl"
    trace_path.write_text("\n".join(json.dumps(r) for r in trace) + "\n", encoding="utf-8")
    lesson = _distill_aar(trace, telemetry_rel)
    mem.store_aar(goal, lesson, len(trace))
    return {"goal": goal, "steps": len(trace), "recalled": len(precedents), "trace_path": str(trace_path)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("goal", nargs="?", default="Diagnose campus IoT motor voltage spikes, missing sensors, and temperature faults.")
    ap.add_argument("--telemetry", default="data/fleet_telemetry.json")
    ap.add_argument("--mock-llm", action="store_true")
    args = ap.parse_args()
    print(json.dumps(run_agent(args.goal, telemetry_rel=args.telemetry, mock_llm=args.mock_llm), indent=2))
