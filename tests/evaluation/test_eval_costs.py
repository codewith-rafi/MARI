from __future__ import annotations

import pytest
from eval_helpers import CONFIGS, make_answer, make_question, make_refusal, make_usage

from mari.config import PROJECT_ROOT, ModelEndpoint
from mari.evaluation.costs import OFF_PEAK, PEAK, estimate, spent, standard_cost
from mari.evaluation.records import CampaignError
from mari.evaluation.versions import find_version, version_probe
from mari.providers.pricing import PriceTable

PRICES = PriceTable.load(PROJECT_ROOT / "configs" / "pricing.yaml")
MODEL = "deepseek-flash"


def test_peak_hours_cost_more():
    assert PRICES.cost(MODEL, 10**6, 0, 0, PEAK) == pytest.approx(2 * PRICES.cost(MODEL, 10**6, 0, 0, OFF_PEAK))


def test_the_estimate_uses_real_answers_when_there_are_any():
    question = make_question()
    config = CONFIGS["E1"]
    guess = estimate([config], {"E1": 10}, [], PRICES, MODEL, 4096)[0]
    assert guess.measured_on == 0
    assert 0 < guess.off_peak < guess.peak < guess.ceiling
    invented = make_answer(question, report=make_refusal(question), usage=[make_usage()] * 2)
    assert estimate([config], {"E1": 10}, [invented], PRICES, MODEL, 4096)[0].measured_on == 0
    real = invented.model_copy(update={"stand_in": False})
    measured = estimate([config], {"E1": 10}, [real], PRICES, MODEL, 4096)[0]
    assert (measured.measured_on, measured.tokens.input, measured.tokens.output) == (1, 2000, 200)
    assert measured.off_peak == pytest.approx(10 * PRICES.cost(MODEL, 2000, 0, 200, OFF_PEAK))


def test_an_unknown_cost_is_not_zero():
    assert spent([]) == 0
    assert spent([make_usage(0.1), make_usage(None)]) is None
    assert estimate([CONFIGS["E0"]], {"E0": 1}, [], PRICES, "no-such-model", 4096)[0].off_peak is None


def test_standard_cost_ignores_time_and_cache():
    cheap = make_usage(0.0001).model_copy(update={"cached_input_tokens": 900})
    dear = make_usage(0.0009).model_copy(update={"started_at": PEAK})
    assert standard_cost([cheap], PRICES) == standard_cost([dear], PRICES)


PAGE = """<table><tr><th>MODEL</th><td><b>deepseek-flash</b></td><td>deepseek-v4-pro</td></tr>
<tr><th>MODEL VERSION</th><td>DeepSeek-<span>V4.1-Flash-1214</span></td><td>DeepSeek-V4-Pro-0813</td></tr></table>
<p>DeepSeek-V4.1-Flash is fast.</p>"""


def test_the_version_is_read_from_the_page():
    assert find_version(PAGE, "deepseek-flash") == "DeepSeek-V4.1-Flash-1214"
    assert find_version(PAGE, "deepseek-v4-pro") == "DeepSeek-V4-Pro-0813"
    assert find_version(PAGE + "DeepSeek-V4.2-Flash-0101", "deepseek-flash") is None
    assert find_version("Page not found", "deepseek-flash") is None


async def test_a_stated_version_wins_and_an_unreadable_page_is_reported(monkeypatch):
    endpoint = ModelEndpoint(base_url="https://api.deepseek.com", model=MODEL)
    assert (await version_probe(endpoint, "DeepSeek-X")()).name == "DeepSeek-X"
    monkeypatch.setattr("mari.evaluation.versions.PRICING_PAGE", "http://127.0.0.1:9/none")
    with pytest.raises(CampaignError, match="--model-version"):
        await version_probe(endpoint)()
    local = ModelEndpoint(base_url="http://localhost:8000/v1", model="my-model")
    assert (await version_probe(local)()).name == "my-model"


def test_a_shared_draft_is_estimated_once():
    configs = [CONFIGS["E4"], CONFIGS["E5"], CONFIGS["E6"]]
    lines = estimate(configs, {"E4": 10, "E5": 10, "E6": 10}, [], PRICES, MODEL, 4096)
    alone = estimate([CONFIGS["E6"]], {"E6": 10}, [], PRICES, MODEL, 4096)
    assert [x.name for x in lines] == ["E4", "E5+E6"]
    assert lines[1].off_peak == alone[0].off_peak


def test_a_call_in_two_answers_is_paid_once():
    draft, check = make_usage(0.1), make_usage(0.2)
    assert spent([draft, draft, check]) == pytest.approx(0.3)
