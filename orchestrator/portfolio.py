"""Portfolio-level decisions and post-delivery signals.

A workflow run decides one attempt: deliver or abandon. This module is
the company-level ledger that survives runs:

- ``record_run(data_dir, entry)`` appends each workflow outcome with its
  cost, so the portfolio can see what the company has tried and what it
  cost.
- ``record_signal(data_dir, ref, signal, note)`` records post-delivery
  truth — the only real quality signal: "ok", "reverted", or
  "regression". ``portfolio_summary`` reports the revert rate.
- ``rank_candidates(candidates, data_dir)`` turns the ledger into a next-
  problem decision: drop candidates whose latest attempt was abandoned
  or reverted, prefer never-tried candidates, then candidates whose last
  delivery stuck.

The ledger is a JSON file at ``<data_dir>/results/portfolio.json``.
"""

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCHEMA_VERSION = 1
VALID_SIGNALS = ("ok", "reverted", "regression")
_DEAD_STATUSES = ("abandoned", "reverted")


def portfolio_path(data_dir: str) -> Path:
    """Return the portfolio ledger path for a data directory."""
    return Path(data_dir) / "results" / "portfolio.json"


def load_portfolio(data_dir: str) -> Dict[str, Any]:
    """Load the portfolio ledger; a missing or corrupt file is an empty ledger."""
    path = portfolio_path(data_dir)
    try:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"version": SCHEMA_VERSION, "records": []}


def _save_portfolio(data_dir: str, data: Dict[str, Any]) -> None:
    path = portfolio_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def _cost_of(entry: Dict[str, Any]) -> float:
    cost = entry.get("cost_summary") or {}
    if isinstance(cost, dict):
        try:
            return float(cost.get("total_cost", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def record_run(data_dir: str, history_entry: Dict[str, Any]) -> Dict[str, Any]:
    """Append a workflow run's outcome to the portfolio ledger.

    Returns the recorded portfolio record.
    """
    data = load_portfolio(data_dir)
    metrics = history_entry.get("outcome_metrics") or {}
    record = {
        "id": len(data["records"]) + 1,
        "history_id": history_entry.get("id"),
        "problem": history_entry.get("problem", ""),
        "status": history_entry.get("status"),
        "delivered": bool(metrics.get("delivered")),
        "abandoned": bool(metrics.get("abandoned")),
        "partial": bool(metrics.get("partial")),
        "cost": _cost_of(history_entry),
        "outcome_metrics": metrics,
        "signals": [],
        "latest_signal": None,
    }
    data["records"].append(record)
    _save_portfolio(data_dir, data)
    return record


def _find_record(data, ref) -> Optional[Dict[str, Any]]:
    for rec in reversed(data["records"]):
        if ref in (rec.get("id"), rec.get("history_id"), rec.get("problem")):
            return rec
    return None


def record_signal(data_dir: str, ref: Any, signal: str, note: str = "") -> Dict[str, Any]:
    """Record post-delivery truth about a delivered run.

    Args:
        ref: portfolio record id, workflow history id, or problem description.
        signal: "ok", "reverted", or "regression".
        note: optional context.

    Raises:
        ValueError: if signal is not one of the valid signals.
        LookupError: if no record matches ref.
    """
    if signal not in VALID_SIGNALS:
        raise ValueError(f"invalid delivery signal: {signal!r} (expected one of {VALID_SIGNALS})")
    data = load_portfolio(data_dir)
    record = _find_record(data, ref)
    if record is None:
        raise LookupError(f"no portfolio record matches {ref!r}")
    record["signals"].append({"signal": signal, "note": str(note)[:500]})
    record["latest_signal"] = signal
    _save_portfolio(data_dir, data)
    return record


def portfolio_summary(data_dir: str) -> Dict[str, Any]:
    """Aggregate company-level outcome stats from the portfolio ledger."""
    records = load_portfolio(data_dir)["records"]
    delivered = sum(1 for r in records if r.get("delivered"))
    abandoned = sum(1 for r in records if r.get("abandoned"))
    reverted = sum(1 for r in records if r.get("latest_signal") == "reverted")
    regressions = sum(1 for r in records if r.get("latest_signal") == "regression")
    return {
        "runs": len(records),
        "delivered": delivered,
        "abandoned": abandoned,
        "reverted": reverted,
        "regressions": regressions,
        "revert_rate": (reverted / delivered) if delivered else 0.0,
        "total_cost": round(sum(_cost_of({"cost_summary": {"total_cost": r.get("cost", 0.0)}})
                                for r in records), 6),
    }


def _latest_status_by_problem(records: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    latest: Dict[str, str] = {}
    for rec in records:
        problem = rec.get("problem", "")
        if rec.get("delivered"):
            latest[problem] = rec.get("latest_signal") or "delivered"
        elif rec.get("abandoned"):
            latest[problem] = "abandoned"
    return latest


def _candidate_description(candidate: Any) -> str:
    if isinstance(candidate, dict):
        return candidate.get("description") or candidate.get("title") or ""
    return str(candidate)


def rank_candidates(candidates: List[Any], data_dir: str) -> List[Any]:
    """Rank candidate problems by the portfolio's history.

    - Candidates whose latest attempt was abandoned or reverted are dropped.
    - Never-tried candidates come first (original order preserved).
    - Candidates whose last delivery stuck come after them.
    """
    latest = _latest_status_by_problem(load_portfolio(data_dir)["records"])
    untried, proven = [], []
    for candidate in candidates:
        status = latest.get(_candidate_description(candidate))
        if status in _DEAD_STATUSES:
            continue
        if status is None:
            untried.append(candidate)
        else:
            proven.append(candidate)
    return untried + proven
