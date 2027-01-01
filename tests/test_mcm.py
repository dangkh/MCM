"""Tests on small synthetic inputs (CPU, no model download)."""
import numpy as np

from mcm.attributes import describe, series_key
from mcm.evaluate import paired_bootstrap, per_user_metrics, rank_by_score
from mcm.memory import CollaborativeMemory, Example, PooledGroups, SemanticScore, Setting
from mcm.preferences import parse_answer
from mcm.prompts import parse_ranking, rerank_prompt
from mcm.relational import AttributeFeatures
from mcm.windows import make_windows

ITEMS = {str(i): {"title": f"Title {i}", "main_cat": ["CDs & Vinyl", "Pop" if i % 2 else "Rock"]} for i in range(10)}


def test_windows_overlap_at_the_end_and_skip_untitled_items():
    items = {**ITEMS, "3": {"title": ""}}
    windows = make_windows([str(i) for i in range(8)], items)
    assert [w.items for w in windows] == [["0", "1", "2"], ["4", "5", "6"], ["5", "6", "7"]]
    assert [w.end for w in windows] == [3, 7, 8]
    assert [w.items for w in make_windows(["1", "2"], items)] == [["1", "2"]]
    assert make_windows(["3"], items) == []


def test_attributes():
    assert series_key("Halo 4 (Xbox 360)") == "halo"
    d = describe({"title": "Halo 4", "main_cat": "Video Games", "description": ["An Xbox 360 shooter"]}, "video")
    assert d["platform"] == "xbox 360" and d["genre"] == "shooter" and d["item type"] is None
    assert describe({"title": "Xbox 360 controller"}, "video")["series"] is None


def test_relational_features():
    f = AttributeFeatures(ITEMS, "music")
    x = dict(zip(f.names, f(["1", "2", "3"], "5")))
    assert x["genre:latest"] == 1 and x["genre:several"] == 1 and x["no_link"] == 0
    assert dict(zip(f.names, f(["1"], "2")))["genre:new"] == 1


def test_semantic_score_prefers_similar_items():
    rng = np.random.default_rng(0)
    score = SemanticScore([np.r_[rng.normal(.2, .05, 1), rng.normal(0, .05, 19)] for _ in range(50)])
    assert score(np.array([.2]))[0] > score(np.array([0.]))[0]


def test_collaborative_memory_leaves_the_user_out():
    examples = [Example("a", 0, [], ["x", "y"]), Example("b", 0, [], ["y", "x"])]
    memory = CollaborativeMemory(examples, PooledGroups(np.zeros((2, 4))), {"x": 0, "y": 1}, Setting(1, 2, 1, False))
    s = memory.score("a", np.zeros(4), ["x", "y"])      # only b's window counts: y was chosen, x was not
    assert s[1] > 0 > s[0]


def test_parsers():
    assert parse_ranking('{"ranking": ["C02", "C02", "C09", "C01"], "reasoning": "it\\\'s C03"}', 3) == [1, 0]
    assert parse_ranking("no answer", 3) == []
    assert parse_answer('Sure: {"preference": "jazz", "attributes": ["bebop"]}') == ("jazz", ["bebop"])
    assert parse_answer("broken {") == ("broken {", [])


def test_prompt_leaves_out_a_dropped_scope():
    item = {"title": "A", "category": "B"}
    prompt = rerank_prompt([item], [item, item], {"local": {"preference": "likes A", "attributes": ["a"]}})
    assert "likes A" in prompt and "Long-term interest" not in prompt and "Use ONLY C01, C02, ..., C02." in prompt


def test_metrics():
    assert rank_by_score([1, 3, 3]) == [1, 2, 0]
    m = per_user_metrics([1, 2, 6])
    assert m[0].tolist() == [1, 1, 1, 1, 1] and m[1][0] == 0 and m[1][3] == 1 and m[2].sum() == 0
    assert paired_bootstrap(m, m)[1].tolist() == [1] * 5
