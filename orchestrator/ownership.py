"""Single-threaded phase ownership.

Every workflow phase has exactly one accountable owner. Consultative
meetings and debates are optional inputs; the owner's output is the
phase artifact and the owner is who the result names as responsible.
Recording the owner per phase makes accountability inspectable in the
result JSON instead of implicit in a panel of prompts.
"""

from datetime import datetime
from typing import Dict, Optional

# One owner per phase (key = short phase key used in artifacts).
PHASE_OWNERS: Dict[str, str] = {
    "research": "Researcher",
    "analysis": "ProductManager",
    "design": "CTO",
    "implementation": "Developer",
    "qa": "QAEngineer",
    "security": "SecurityEngineer",
    "delivery": "Developer",
    "retrospective": "CEO",
    "data_analysis": "DataAnalyst",
    "design_review": "CTO",
    "opportunity": "CEO",
    "ceo_approval": "CEO",
}


def owner_for(phase: str) -> str:
    """Return the single accountable owner for a phase key.

    Raises:
        ValueError: if the phase key is not registered.
    """
    try:
        return PHASE_OWNERS[phase]
    except KeyError:
        raise ValueError(f"unknown phase for ownership: {phase!r}") from None


def record_phase_owner(workflow, phase: str, note: str = "") -> str:
    """Record the accountable owner of a phase on the workflow artifacts.

    Returns:
        The owner's agent name.
    """
    owner = owner_for(phase)
    owners = workflow.state.artifacts.setdefault("phase_owners", {})
    owners[phase] = {
        "owner": owner,
        "note": str(note)[:300],
        "ts": datetime.now().isoformat(timespec="seconds"),
    }
    return owner


def owner_of(workflow, phase: str) -> Optional[str]:
    """Return the recorded owner for a phase, or None if not recorded."""
    owners = workflow.state.artifacts.get("phase_owners", {})
    entry = owners.get(phase) if isinstance(owners, dict) else None
    if isinstance(entry, dict):
        return entry.get("owner")
    return None
