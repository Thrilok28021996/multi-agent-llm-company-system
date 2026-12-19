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
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from utils.file_lock import file_lock

SCHEMA_VERSION = 1
VALID_SIGNALS = ("ok", "reverted", "regression")
_DEAD_STATUSES = ("abandoned", "reverted", "regression")


def portfolio_path(data_dir: str) -> Path:
    """Return the portfolio ledger path for a data directory."""
    return Path(data_dir) / "results" / "portfolio.json"


def load_portfolio(data_dir: str) -> Dict[str, Any]:
    """Load the portfolio ledger.

    A missing file is an empty ledger. A corrupt file is moved aside to
    ``portfolio.json.corrupt`` (never silently wiped) and an empty ledger
    is returned.
    """
    path = portfolio_path(data_dir)
    if not path.exists():
        return {"version": SCHEMA_VERSION, "records": []}
    try:
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict) and isinstance(data.get("records"), list):
            return data
    except (OSError, ValueError):
        pass
    try:
        path.replace(path.with_name(path.name + ".corrupt"))
    except OSError:
        pass
    return {"version": SCHEMA_VERSION, "records": []}


def _atomic_write_portfolio(path: Path, data: Dict[str, Any]) -> None:
    """Write the ledger atomically (temp file + rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _save_portfolio(data_dir: str, data: Dict[str, Any]) -> None:
    _atomic_write_portfolio(portfolio_path(data_dir), data)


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

    Runs under the portfolio file lock with an atomic write, so two
    concurrent runs cannot lose each other's record or reuse ids.

    Returns the recorded portfolio record.
    """
    path = portfolio_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = history_entry.get("outcome_metrics") or {}
    with file_lock(path, exclusive=True, timeout=10.0):
        data = load_portfolio(data_dir)
        next_id = max([int(r.get("id", 0) or 0) for r in data["records"]] + [0]) + 1
        record = {
            "id": next_id,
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


def _norm_text(text: Any) -> str:
    """Normalize problem text for candidate/ledger matching."""
    return " ".join(str(text or "").lower().split())


def _find_record(data, ref) -> Optional[Dict[str, Any]]:
    if ref is None:
        raise LookupError("empty reference")
    if isinstance(ref, str) and not ref.strip():
        raise LookupError("empty reference")
    ref_norm = _norm_text(ref)
    for rec in reversed(data["records"]):
        if ref == rec.get("id") or ref == rec.get("history_id"):
            return rec
        problem = rec.get("problem")
        if problem is not None and _norm_text(problem) == ref_norm:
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
    path = portfolio_path(data_dir)
    with file_lock(path, exclusive=True, timeout=10.0):
        data = load_portfolio(data_dir)
        record = _find_record(data, ref)
        if record is None:
            raise LookupError(f"no portfolio record matches {ref!r}")
        if not record.get("delivered"):
            raise ValueError("signals apply to delivered runs only")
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
        problem = _norm_text(rec.get("problem", ""))
        if not problem:
            continue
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
        desc = _norm_text(_candidate_description(candidate))
        if not desc:
            untried.append(candidate)  # unidentifiable -> never tried
            continue
        status = latest.get(desc)
        if status in _DEAD_STATUSES:
            continue
        if status is None:
            untried.append(candidate)
        else:
            proven.append(candidate)
    return untried + proven
