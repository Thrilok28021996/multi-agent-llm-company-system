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


class TestReviewHardening:
    def _run(self, tmp_path, problem="problem A", delivered=True, abandoned=False):
        return record_run(str(tmp_path), {
            "id": 1, "status": "completed", "problem": problem,
            "outcome_metrics": {"delivered": delivered, "abandoned": abandoned},
            "cost_summary": {"total_cost": 0.01},
        })

    def test_signal_requires_delivered_run(self, tmp_path):
        self._run(tmp_path, problem="bad", delivered=False, abandoned=True)
        with pytest.raises(ValueError):
            record_signal(str(tmp_path), "bad", "reverted")

    def test_signal_empty_ref_raises(self, tmp_path):
        self._run(tmp_path)
        with pytest.raises(LookupError):
            record_signal(str(tmp_path), "", "ok")
        with pytest.raises(LookupError):
            record_signal(str(tmp_path), None, "ok")

    def test_regression_counts_as_dead_candidate(self, tmp_path):
        self._run(tmp_path, problem="E")
        record_signal(str(tmp_path), "E", "regression")
        ranked = rank_candidates([{"description": "E"}, {"description": "F"}], str(tmp_path))
        assert [c["description"] for c in ranked] == ["F"]

    def test_normalized_description_matches_and_untried_first(self, tmp_path):
        self._run(tmp_path, problem="Build a CLI todo app")
        record_signal(str(tmp_path), "build  A CLI todo app", "ok")  # normalized match
        ranked = rank_candidates(
            [{"description": "Build a CLI todo app"}, {"description": "Unrelated"}], str(tmp_path))
        assert [c["description"] for c in ranked][0] == "Unrelated"

    def test_corrupt_ledger_is_moved_aside(self, tmp_path):
        path = portfolio_path(str(tmp_path))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json")
        assert load_portfolio(str(tmp_path))["records"] == []
        assert path.with_name(path.name + ".corrupt").exists()

    def test_ids_do_not_reuse_after_delete(self, tmp_path):
        self._run(tmp_path, problem="A")
        p = portfolio_path(str(tmp_path))
        data = json.loads(p.read_text())
        data["records"][0]["id"] = 7
        p.write_text(json.dumps(data))
        rec = self._run(tmp_path, problem="B")
        assert rec["id"] == 8

    def test_persist_uses_file_lock_and_atomic_write(self, tmp_path, monkeypatch):
        import importlib
        fl = importlib.import_module("utils.file_lock")
        called = []
        real = fl.file_lock

        def spy(path, *a, **k):
            called.append(Path(path))
            return real(path, *a, **k)
        monkeypatch.setattr(fl, "file_lock", spy)

        wf = CompanyWorkflow.__new__(CompanyWorkflow)
        wf.data_dir = str(tmp_path)
        wf._persist_result({
            "status": "completed", "problem": {"description": "p", "domain": "d"},
            "started_at": None, "completed_at": None, "duration_seconds": 1.0,
            "decisions": [], "artifacts": {"outcome_metrics": {"delivered": True},
                                           "cost_summary": {"total_cost": 0.1}},
        })
        assert any("workflow_history.json" in str(p) for p in called)
        assert not list((tmp_path / "results").glob("*.tmp"))

    def test_lock_failure_skips_history_without_crashing(self, tmp_path, monkeypatch):
        import importlib
        fl = importlib.import_module("utils.file_lock")
        monkeypatch.setattr(fl, "file_lock", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("lock busy")))
        wf = CompanyWorkflow.__new__(CompanyWorkflow)
        wf.data_dir = str(tmp_path)
        wf._persist_result({
            "status": "completed", "problem": {"description": "p", "domain": "d"},
            "started_at": None, "completed_at": None, "duration_seconds": 1.0,
            "decisions": [], "artifacts": {"outcome_metrics": {"delivered": True}},
        })
        # No unlocked write: losing this run beats clobbering another run's entry.
        assert not (tmp_path / "results" / "workflow_history.json").exists()
        assert not (tmp_path / "results" / "portfolio.json").exists()

    def test_portfolio_record_takes_the_lock(self, tmp_path, monkeypatch):
        import orchestrator.portfolio as portfolio_mod
        called = []
        real = portfolio_mod.file_lock

        def spy(path, *a, **k):
            called.append(Path(path))
            return real(path, *a, **k)
        monkeypatch.setattr(portfolio_mod, "file_lock", spy)
        rec = record_run(str(tmp_path), {
            "id": 1, "status": "completed", "problem": "p",
            "outcome_metrics": {"delivered": True}, "cost_summary": {"total_cost": 0.1}})
        record_signal(str(tmp_path), rec["id"], "ok")
        assert any(p.name == "portfolio.json" for p in called)
        assert sum(1 for p in called if p.name == "portfolio.json") == 2

    def test_qa_no_problem_records_no_owner(self):
        from orchestrator.phases.quality import _run_qa_phase
        from tests.test_workflow_phases import make_workflow
        import asyncio
        wf = make_workflow()
        assert asyncio.run(_run_qa_phase(wf)) is False
        assert "phase_owners" not in wf.state.artifacts
