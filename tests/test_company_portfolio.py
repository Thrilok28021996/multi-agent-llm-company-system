"""Regression tests for company realism wave 3.

Portfolio ledger + post-delivery signals + candidate ranking;
history persistence guarded by a lock and joined to the portfolio;
phase owner guard across phase modules.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from orchestrator.portfolio import (
    load_portfolio,
    portfolio_path,
    portfolio_summary,
    rank_candidates,
    record_run,
    record_signal,
)
from orchestrator.workflow import CompanyWorkflow

REPO = Path(__file__).resolve().parents[1]


class TestPortfolioLedger:
    def _run(self, tmp_path, status="completed", delivered=True, abandoned=False,
             problem="problem A", cost=0.07):
        return record_run(str(tmp_path), {
            "id": 1,
            "status": status,
            "problem": problem,
            "outcome_metrics": {"delivered": delivered, "abandoned": abandoned,
                                "rework_rounds": 0},
            "cost_summary": {"total_cost": cost},
        })

    def test_record_run_and_summary(self, tmp_path):
        self._run(tmp_path)
        self._run(tmp_path, problem="problem B", delivered=False, abandoned=True,
                  status="failed", cost=0.03)
        rec = load_portfolio(str(tmp_path))["records"]
        assert len(rec) == 2
        s = portfolio_summary(str(tmp_path))
        assert s["runs"] == 2
        assert s["delivered"] == 1 and s["abandoned"] == 1
        assert s["revert_rate"] == 0.0
        assert s["total_cost"] == pytest.approx(0.10)

    def test_signals_require_valid_values(self, tmp_path):
        self._run(tmp_path)
        with pytest.raises(ValueError):
            record_signal(str(tmp_path), 1, "great")
        with pytest.raises(LookupError):
            record_signal(str(tmp_path), 999, "ok")
        record_signal(str(tmp_path), 1, "ok", "works")
        record_signal(str(tmp_path), 1, "reverted", "regression found")
        rec = load_portfolio(str(tmp_path))["records"][0]
        assert [s["signal"] for s in rec["signals"]] == ["ok", "reverted"]
        assert rec["latest_signal"] == "reverted"
        s = portfolio_summary(str(tmp_path))
        assert s["reverted"] == 1
        assert s["revert_rate"] == 1.0

    def test_signal_lookup_by_problem_and_history_id(self, tmp_path):
        self._run(tmp_path, problem="problem A")
        record_signal(str(tmp_path), "problem A", "regression", "broke")
        assert load_portfolio(str(tmp_path))["records"][0]["latest_signal"] == "regression"
        with pytest.raises(LookupError):
            record_signal(str(tmp_path), "problem Z", "ok")

    def test_rank_candidates_drops_dead_and_prefers_untried(self, tmp_path):
        # A delivered ok; B delivered then reverted; C abandoned; D never tried
        self._run(tmp_path, problem="A")
        record_signal(str(tmp_path), "A", "ok")
        self._run(tmp_path, problem="B")
        record_signal(str(tmp_path), "B", "reverted")
        self._run(tmp_path, problem="C", delivered=False, abandoned=True, status="failed")
        candidates = [
            {"description": "B"}, {"description": "A"},
            {"description": "D"}, {"description": "C"},
        ]
        ranked = [c["description"] for c in rank_candidates(candidates, str(tmp_path))]
        assert ranked[0] == "D"          # never tried first
        assert "A" in ranked             # proven stays
        assert "B" not in ranked and "C" not in ranked


class TestPersistResultWithPortfolio:
    def test_persist_writes_history_and_portfolio(self, tmp_path):
        wf = CompanyWorkflow.__new__(CompanyWorkflow)
        wf.data_dir = str(tmp_path)
        result = {
            "status": "completed",
            "problem": {"description": "p", "domain": "d"},
            "started_at": None, "completed_at": None, "duration_seconds": 1.0,
            "decisions": [],
            "artifacts": {
                "outcome_metrics": {"delivered": True, "abandoned": False},
                "cost_summary": {"total_cost": 0.5},
            },
        }
        wf._persist_result(result)
        wf._persist_result(result)  # second run appends; portfolio grows

        hist = json.loads((tmp_path / "results" / "workflow_history.json").read_text())
        assert [h["id"] for h in hist] == [1, 2]
        assert portfolio_path(str(tmp_path)).exists()
        recs = load_portfolio(str(tmp_path))["records"]
        assert len(recs) == 2
        assert recs[0]["delivered"] is True
        assert recs[0]["cost"] == 0.5


class TestPhaseOwnerGuard:
    def test_phase_modules_record_their_owner(self):
        expected = {
            "research.py": "research", "analysis.py": "analysis",
            "design.py": "design", "implementation.py": "implementation",
            "quality.py": "qa", "delivery.py": "delivery",
            "retrospective.py": "retrospective",
        }
        for filename, phase in expected.items():
            src = (REPO / "orchestrator" / "phases" / filename).read_text()
            assert f'record_phase_owner(workflow, "{phase}")' in src, filename
        q = (REPO / "orchestrator" / "phases" / "quality.py").read_text()
        assert 'record_phase_owner(workflow, "security")' in q
