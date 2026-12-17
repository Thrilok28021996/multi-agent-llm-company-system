"""Regression tests for the company-realism changes.

Covered: the escalation terminal rung (ABANDON past the rework ceiling),
the QA hard gate on CEO approval, meetings off by default, and the
abandonment bookkeeping helper.
"""

import asyncio
import inspect
from types import SimpleNamespace

import pytest

from orchestrator.escalation import (
    MAX_REWORK_ROUNDS,
    EscalationAction,
    EscalationManager,
)
from orchestrator.phase_types import WorkflowPhase
from orchestrator.phases.approval import _run_ceo_approval
from orchestrator.workflow import CompanyWorkflow


class TestAbandonRung:
    def test_round_within_budget_returns_strategy(self):
        mgr = EscalationManager()
        action = mgr.should_escalate(
            round=3, qa_verdict="failed", dev_fix_count=2, failure_history=["e"]
        )
        assert action != EscalationAction.ABANDON

    def test_round_past_ceiling_abandons(self):
        mgr = EscalationManager()
        action = mgr.should_escalate(
            round=MAX_REWORK_ROUNDS + 1,
            qa_verdict="failed",
            dev_fix_count=8,
            failure_history=["e"],
        )
        assert action == EscalationAction.ABANDON

    def test_ceiling_round_itself_still_rework(self):
        mgr = EscalationManager()
        action = mgr.should_escalate(
            round=MAX_REWORK_ROUNDS, qa_verdict="failed", dev_fix_count=8,
            failure_history=["e"],
        )
        assert action != EscalationAction.ABANDON

    def test_custom_cap_respected(self):
        mgr = EscalationManager(max_rounds=2)
        assert mgr.should_escalate(round=2, qa_verdict="failed", dev_fix_count=0,
                                   failure_history=["e"]) != EscalationAction.ABANDON
        assert mgr.should_escalate(round=3, qa_verdict="failed", dev_fix_count=1,
                                   failure_history=["e"]) == EscalationAction.ABANDON

    def test_max_rounds_must_be_positive(self):
        with pytest.raises(ValueError):
            EscalationManager(max_rounds=0)

    def test_abandon_is_recorded(self):
        mgr = EscalationManager(max_rounds=1)
        mgr.should_escalate(round=2, qa_verdict="failed", dev_fix_count=1,
                            failure_history=["e"])
        outcomes = [a.outcome for a in mgr.strategy_memory.tried_approaches]
        assert "abandoned" in outcomes


class TestQAHardGate:
    def _stub(self, verdict):
        wf = SimpleNamespace(
            state=SimpleNamespace(
                phase=WorkflowPhase.CEO_APPROVAL,
                current_problem=SimpleNamespace(
                    description="p", to_dict=lambda: {"description": "p"}),
                artifacts={"qa_validation": {"verdict": verdict}},
                decisions=[],
            ),
            plan_manager=SimpleNamespace(current_plan=None),
            structured_logger=SimpleNamespace(info=lambda *a, **k: None),
            ceo=SimpleNamespace(execute_task=None),
            performance_tracker=SimpleNamespace(),
            trust_tracker=SimpleNamespace(),
            agent_pool=SimpleNamespace(),
            enable_learning=False,
        )
        return wf

    def test_fail_verdict_blocks_ceo_approval(self):
        wf = self._stub("fail")
        assert asyncio.run(_run_ceo_approval(wf)) is False
        assert wf.state.artifacts["approval_blocked_by"] == "qa"

    def test_uppercase_fail_blocks(self):
        wf = self._stub("FAIL")
        assert asyncio.run(_run_ceo_approval(wf)) is False
        assert wf.state.artifacts["approval_blocked_by"] == "qa"

    def test_pass_with_issues_does_not_block(self):
        wf = self._stub("pass_with_issues")
        with pytest.raises(TypeError):
            asyncio.run(_run_ceo_approval(wf))
        assert "approval_blocked_by" not in wf.state.artifacts

    def test_pass_verdict_does_not_block(self):
        wf = self._stub("pass")
        # It proceeds to the CEO; the stub's execute_task is None -> TypeError.
        with pytest.raises(TypeError):
            asyncio.run(_run_ceo_approval(wf))
        assert "approval_blocked_by" not in wf.state.artifacts


class TestBudgetDefaults:
    def test_meetings_off_by_default(self):
        sig = inspect.signature(CompanyWorkflow.__init__)
        assert sig.parameters["enable_meetings"].default is False

    def test_debate_is_opt_in(self):
        sig = inspect.signature(CompanyWorkflow.__init__)
        assert sig.parameters["enable_debate"].default is False


class TestAbandonHelper:
    def test_abandon_sets_failed_state_and_artifact(self):
        wf = CompanyWorkflow.__new__(CompanyWorkflow)
        wf.state = SimpleNamespace(
            artifacts={}, phase=WorkflowPhase.IMPLEMENTATION, error=None)
        wf._abandon_attempt("escalation budget exhausted", 9, "last failure detail")
        assert wf.state.phase == WorkflowPhase.FAILED
        assert "Abandoned after 9 rounds" in wf.state.error
        block = wf.state.artifacts["abandonment"]
        assert block["reason"] == "escalation budget exhausted"
        assert block["rounds"] == 9
        assert "reallocate" in block["recommendation"]
