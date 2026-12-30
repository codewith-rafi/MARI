"""The agents with the real figure reader. Only the model's replies are scripted."""

from __future__ import annotations

import pytest
from fakes import Script, make_backends
from langgraph.checkpoint.memory import InMemorySaver

from mari.agents.system import AgentSystem
from mari.config import PROJECT_ROOT
from mari.contracts.experiment import load_experiments
from mari.mcp_server.server import create_server
from mari.runtime import checkpoint_serializer

reader_module = pytest.importorskip("mari.multimodal.interpreter", reason="the figure part is not merged yet")
Image = pytest.importorskip("PIL.Image")

CONFIGS = load_experiments(PROJECT_ROOT / "configs" / "experiments")
QUESTION = "What F1 did AlphaCXR reach on CheXpert?"
FIGURE = {
    "visual_type": "bar_chart",
    "description": "Bars compare the classes.",
    "answer": "Class 1 has the highest accuracy, 0.66.",
    "values": [{"name": "accuracy, class 1", "value": "0.66", "source": "estimated"}],
}


@pytest.mark.parametrize("name", ["E5", "E6", "S1"])
@pytest.mark.parametrize("answerable", [True, False])
async def test_figures_are_read_through_the_workflow(name, answerable, tmp_path):
    backends = make_backends(tmp_path)
    for path in (tmp_path / "papers").rglob("*.png"):
        Image.new("RGB", (64, 48), "white").save(path)
    looks = [
        {"action": "search_passages", "arguments": {"query": QUESTION}},
        lambda r: {
            "keep": ["N1"],
            "action": "look_at_visual",
            "arguments": {"element_id": "PMC1-fig-1", "question": QUESTION},
        },
        {"action": "finish"},
    ]
    model = Script(
        planner={"sub_questions": [{"text": QUESTION, "needs": ["text", "figure"], "search_queries": [QUESTION]}]},
        single_agent=looks,
        visual_figure={**FIGURE, "answerable": answerable},
    )
    repository = backends.repository
    reader = reader_module.VlmInterpreter(model, backends.files, repository.elements, tmp_path / "tiles")
    agents = AgentSystem(
        llm=model,
        tools=create_server(backends),
        visuals=reader,
        checkpointer=InMemorySaver(serde=checkpoint_serializer()),
    )
    outcome = await agents.start(QUESTION, CONFIGS[name], "r1")

    assert outcome.errors == []
    assert outcome.report.status == "answered"
    assert any(u.images for u in outcome.usage)
    writer = next(r for r in model.requests if r.prompt_name == "synthesis")
    assert (FIGURE["answer"] in writer.user) == answerable
