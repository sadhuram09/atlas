"""
tests/integration/test_memory_guides_retries.py

Checks the whole claim "past failures guide retries", not only its parts:
  task 1 fails, is fixed, and the right pair is saved
  task 2 hits a similar error, and its retry prompt contains the earlier fix

Only the LLM and the sandbox are fake. Both retry paths are covered.
"""

from __future__ import annotations

import asyncio

import pytest

from atlas.agents.coder import CoderAgent
from atlas.api.task_service import TaskService
from atlas.contracts import ModelTier, TaskRequest, TestResult
from atlas.contracts_v2 import ComplexityScore, ExecutionPlan, SubTaskNode, SubTaskStatus
from atlas.critic_loop import CriticLoop
from atlas.memory.failure_memory import FailureMemory, failure_memory
from atlas.orchestrator import Orchestrator
from atlas.tools.sandbox import DockerSandbox

HEADER = "============================= test session starts ==============================\ncollecting ... collected 1 item\n\n"


def failed(error: str) -> TestResult:
    out = f"{HEADER}test_solution.py::test_it FAILED [100%]\n\n{error}\n1 failed in 0.02s"
    return TestResult(passed=False, exit_code=1, stdout=out, stderr="", test_count=1,
                      failed_tests=["test_it"], duration_ms=5)


PASSED = TestResult(passed=True, exit_code=0, stdout=f"{HEADER}test_solution.py::test_it PASSED [100%]\n1 passed",
                    stderr="", test_count=1, failed_tests=[], duration_ms=5)

SUM_ERROR = failed("E   assert -1 == 5\nE    +  where -1 = add(2, 3)")
OTHER_SUM_ERROR = failed("E   assert 1 == 7\nE    +  where 1 = total(4, 3)")
KEY_ERROR = failed("solution.py:2: in get\n    return d[k]\nE   KeyError: 'z'")


def reply(code: str) -> str:
    return f"```python\n{code}\n```\n```python\ndef test_it():\n    pass\n```"


BAD_ADD = "def add(a, b):\n    return a - b"
GOOD_ADD = "def add(a, b):\n    return a + b"


@pytest.fixture(params=["orchestrator", "critic_loop"])
def run(request, monkeypatch):
    """Run one task through a retry path. Returns the prompts sent to the LLM."""
    monkeypatch.setenv("ENVIRONMENT", "production")  # keyword search, no model download
    failure_memory.initialize()

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))

    async def _run(codes: list[str], results: list[TestResult], tier=ModelTier.BALANCED) -> list[dict]:
        calls: list[dict] = []
        replies, outcomes = iter(codes), iter(results)

        async def fake_complete(self, prompt, system=None, tier=None, **_):
            calls.append({"prompt": prompt, "tier": tier})
            return reply(next(replies))

        monkeypatch.setattr(CoderAgent, "complete", fake_complete)
        monkeypatch.setattr(DockerSandbox, "_run_sync", lambda *a, **k: next(outcomes))

        svc = TaskService()
        req = TaskRequest(title="Small task", description="Write a small function", language="python")
        task = await svc.create(req)

        if request.param == "critic_loop":
            await CriticLoop(task.task_id, svc).run(req)
        else:
            node = SubTaskNode(id="s1", title="Small task", description="Write a small function",
                               depends_on=[], order=0, status=SubTaskStatus.READY, assigned_tier=tier)
            plan = ExecutionPlan(
                task_id=task.task_id, nodes=[node], edges=[], execution_waves=[["s1"]],
                complexity=ComplexityScore(score=5, tier=tier, reasoning="", estimated_subtasks=1,
                                           requires_parallel=False),
            )
            assert (await Orchestrator(task.task_id, svc).execute(plan, req)).success
        return calls

    _run.path = request.param
    return _run


async def test_saves_the_broken_code_and_its_error(run):
    await run([BAD_ADD, GOOD_ADD], [SUM_ERROR, PASSED])

    (p,) = failure_memory._patterns
    assert (p.failed_code, p.fixed_code) == (BAD_ADD, GOOD_ADD)
    assert p.error_type == "AssertionError"
    assert "assert -1 == 5" in p.error_summary
    assert "PASSED" not in p.error_summary
    assert p.fix_description == "Removed: return a - b | Added: return a + b"


async def test_similar_error_gets_the_past_fix(run):
    await run([BAD_ADD, GOOD_ADD], [SUM_ERROR, PASSED])
    calls = await run(["def total(a, b):\n    return a - b", "def total(a, b):\n    return a + b"],
                      [OTHER_SUM_ERROR, PASSED])

    assert "ATLAS MEMORY" not in calls[0]["prompt"]
    assert "ATLAS MEMORY" in calls[1]["prompt"]
    assert "Removed: return a - b | Added: return a + b" in calls[1]["prompt"]


async def test_unrelated_error_gets_no_past_fix(run):
    await run([BAD_ADD, GOOD_ADD], [SUM_ERROR, PASSED])
    calls = await run(["def get(d, k):\n    return d[k]", "def get(d, k):\n    return d.get(k)"],
                      [KEY_ERROR, PASSED])

    assert "ATLAS MEMORY" not in calls[1]["prompt"]


async def test_nothing_saved_when_only_the_test_changed(run):
    await run([GOOD_ADD, GOOD_ADD], [SUM_ERROR, PASSED])
    assert failure_memory.pattern_count == 0


async def test_coder_uses_the_tier_the_governor_approved(run):
    if run.path == "critic_loop":
        pytest.skip("the short path has no Governor routing")
    calls = await run([GOOD_ADD], [PASSED], tier=ModelTier.POWERFUL)
    assert calls[0]["tier"] == ModelTier.POWERFUL


async def test_memory_survives_restart_without_old_bad_records(run):
    await run([BAD_ADD, GOOD_ADD], [SUM_ERROR, PASSED])
    good = failure_memory._patterns[0]
    failure_memory._patterns.append(good.model_copy(update={"id": "old", "failed_code": GOOD_ADD}))
    failure_memory._save_metadata()

    restarted = FailureMemory()
    restarted.initialize()
    assert [p.id for p in restarted._patterns] == [good.id]
