"""Regression tests for company-realism wave 2.

Covers: persisted outcome_metrics + cost join in workflow_history,
verification budget from meetings-off savings (extra QA pass), and
single-threaded phase ownership.
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.ownership import (
    PHASE_OWNERS,
    owner_for,
    owner_of,
    record_phase_owner,
)
from orchestrator.phases.quality import _extra_verification_passes, _run_qa_phase
from orchestrator.workflow import CompanyWorkflow, verification_budget_for
from tests.test_workflow_phases import make_problem, make_workflow, task_result


class TestPhaseOwners:
    def test_every_phase_has_exactly_one_owner(self):
        expected = {"research", "analysis", "design", "implementation",
                    "qa", "security", "delivery", "retrospective"}
        assert expected <= set(PHASE_OWNERS)
        assert PHASE_OWNERS["qa"] == "QAEngineer"
        assert PHASE_OWNERS["design"] == "CTO"
        assert PHASE_OWNERS["implementation"] == "Developer"
        assert all(isinstance(v, str) and v for v in PHASE_OWNERS.values())

    def test_unknown_phase_raises(self):
        with pytest.raises(ValueError):
            owner_for("no_such_phase")

    def test_record_phase_owner_writes_artifacts(self):
        wf = SimpleNamespace(state=SimpleNamespace(artifacts={}))
        owner = record_phase_owner(wf, "qa", note="first pass")
        assert owner == "QAEngineer"
        assert wf.state.artifacts["phase_owners"]["qa"]["owner"] == "QAEngineer"
        assert owner_of(wf, "qa") == "QAEngineer"
        assert owner_of(wf, "research") is None


class TestPersistedOutcomeMetrics:
    def test_persist_result_includes_metrics_and_cost(self, tmp_path):
        wf = CompanyWorkflow.__new__(CompanyWorkflow)
        wf.data_dir = str(tmp_path)
        result = {
            "status": "completed",
            "problem": {"description": "p", "domain": "d"},
            "started_at": None,
            "completed_at": None,
            "duration_seconds": 1.0,
            "decisions": [],
            "artifacts": {
                "outcome_metrics": {"delivered": True, "abandoned": False, "rework_rounds": 0},
                "cost_summary": {"total_cost": 0.12, "sessions": 1},
            },
        }
        wf._persist_result(result)
        hist = json.loads((tmp_path / "results" / "workflow_history.json").read_text())
        assert hist[-1]["outcome_metrics"]["delivered"] is True
        assert hist[-1]["cost_summary"]["total_cost"] == 0.12


class TestVerificationBudget:
    def test_constructor_mapping(self):
        assert verification_budget_for(False) == 1   # meetings off -> funded
        assert verification_budget_for(True) == 0    # meetings on -> none

    def test_bool_is_not_a_budget(self):
        assert _extra_verification_passes(SimpleNamespace(verification_budget=True)) == 0

    def test_budget_helper(self):
        assert _extra_verification_passes(SimpleNamespace(verification_budget=1)) == 1
        assert _extra_verification_passes(SimpleNamespace(verification_budget=0)) == 0
        assert _extra_verification_passes(SimpleNamespace()) == 0
        # MagicMock attribute (not an int) must not be treated as a budget.
        assert _extra_verification_passes(MagicMock()) == 0

    def _stub(self, side_effect):
        wf = make_workflow()
        wf.state.current_problem = make_problem()
        wf.trust_tracker.get_review_threshold = MagicMock(return_value="standard")
        wf.qa_engineer = MagicMock()
        wf.qa_engineer._last_fp_score = 1.0
        wf.qa_engineer.execute_task = AsyncMock(side_effect=side_effect)
        wf.verification_budget = 1
        return wf

    def test_extra_pass_fail_fails_qa(self):
        wf = self._stub([
            task_result({"criterion_results": []}),   # test plan
            task_result({"verdict": "pass"}),         # first validation
            task_result({"summary": "report"}),       # report
            task_result({"verdict": "fail"}),         # funded second pass
        ])
        passed = asyncio.run(_run_qa_phase(wf))
        assert passed is False
        assert wf.state.artifacts["verification_budget"]["extra_passes"] == 1
        assert wf.state.artifacts["verification_budget"]["extra_passes_run"] == 1
        assert wf.state.artifacts["verification_budget"]["source"] == "meetings_off_savings"
        assert wf.state.artifacts["qa_validation_extra_passes"] == [{"verdict": "fail"}]
        assert wf.state.artifacts["qa_validation"]["verdict"] == "fail"

    def test_extra_pass_pass_keeps_qa_green(self):
        wf = self._stub([
            task_result({"criterion_results": []}),
            task_result({"verdict": "pass"}),
            task_result({"summary": "report"}),
            task_result({"verdict": "pass"}),
        ])
        passed = asyncio.run(_run_qa_phase(wf))
        assert passed is True
        assert wf.state.artifacts["verification_budget"]["extra_passes"] == 1

    def test_extra_pass_skipped_when_first_pass_fails(self):
        wf = self._stub([
            task_result({"criterion_results": []}),   # test plan
            task_result({"verdict": "fail"}),         # first validation fails
            task_result({"summary": "report"}),       # report
        ])
        wf.verification_budget = 1
        passed = asyncio.run(_run_qa_phase(wf))
        assert passed is False
        assert wf.state.artifacts["verification_budget"]["extra_passes_run"] == 0
        assert "qa_validation_extra_passes" not in wf.state.artifacts

    def test_no_budget_no_extra_call(self):
        wf = self._stub([
            task_result({"criterion_results": []}),
            task_result({"verdict": "pass"}),
            task_result({"summary": "report"}),
        ])
        wf.verification_budget = 0
        passed = asyncio.run(_run_qa_phase(wf))
        assert passed is True
        assert wf.state.artifacts["verification_budget"]["extra_passes"] == 0
        assert "qa_validation_extra_passes" not in wf.state.artifacts
