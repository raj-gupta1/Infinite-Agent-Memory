"""Procedural memory: list skills, inspect them, approve or reject proposals."""

from __future__ import annotations

from fastapi import APIRouter

from ...storage import GLOBAL
from ..deps import System
from ..errors import NotFound
from ..schemas import Skill, SkillDecision

router = APIRouter(tags=["skills"])


@router.get("/skills", response_model=list[Skill], summary="Built-in skills")
def builtin(system: System) -> list[Skill]:
    system.seed_skills()
    return system.store.skills.list(GLOBAL, statuses=("active",))


@router.get("/users/{user_id}/skills", response_model=list[Skill], summary="Skills the agent uses for a user")
def user_skills(user_id: str, system: System, all: bool = False) -> list[Skill]:
    """Active skills (the user's own plus built-ins they don't shadow). `all=true` lists
    every version of the user's learned skills, including proposals and rejections."""
    return system.store.skills.list(user_id) if all else system.store.skills.active_for(user_id)


def _owned(system, user_id: str, skill_id: str) -> Skill:
    skill = system.store.skills.get(skill_id)
    if skill is None or skill.user_id != user_id:
        raise NotFound(f"skill {skill_id} of user {user_id}")
    return skill


@router.get("/users/{user_id}/skills/{skill_id}", response_model=Skill, summary="A skill, with its gate report")
def get_skill(user_id: str, skill_id: str, system: System) -> Skill:
    return _owned(system, user_id, skill_id)


@router.post("/users/{user_id}/skills/{skill_id}/approve", response_model=Skill, summary="Approve a proposed skill")
def approve(user_id: str, skill_id: str, body: SkillDecision, system: System) -> Skill:
    skill = _owned(system, user_id, skill_id)
    if skill.status != "proposed":
        raise ValueError(f"{skill_id} is {skill.status}, not a pending proposal")
    return system.store.skills.activate(skill_id, {**skill.gate_report, "decision": "approved via API", "reason": body.reason})


@router.post("/users/{user_id}/skills/{skill_id}/reject", response_model=Skill, summary="Reject a proposed skill")
def reject(user_id: str, skill_id: str, body: SkillDecision, system: System) -> Skill:
    skill = _owned(system, user_id, skill_id)
    if skill.status != "proposed":
        raise ValueError(f"{skill_id} is {skill.status}, not a pending proposal")
    return system.store.skills.reject(skill_id, {**skill.gate_report, "decision": "rejected via API", "reason": body.reason})
