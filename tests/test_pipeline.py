"""Logic tests with a fake LLM. No Neo4j and no API key needed."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import MAX_ROWS, NO_DATA, ask_graph, check_cypher, parse_llm_json, with_limit  # noqa: E402

GOOD = '{"cypher": "MATCH (c:Customer) RETURN c.customer_name AS name", "explanation": "names"}'


class FakeLLM:
    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def __call__(self, system, prompt, json_mode):
        self.prompts.append(prompt)
        return self.replies.pop(0)


def test_answer_comes_from_the_rows():
    llm = FakeLLM(GOOD, "There is one customer: Orion.")
    result = ask_graph("Who are the customers?", llm, lambda q: [{"name": "Orion"}], "", "")
    assert result["answer"] == "There is one customer: Orion."
    assert "Orion" in llm.prompts[1]


@pytest.mark.parametrize("rows", [[], [{"name": None}], [{"total": None, "names": []}]])
def test_no_data_never_reaches_the_llm(rows):
    llm = FakeLLM(GOOD)   # a second call would fail: there is no second reply
    assert ask_graph("?", llm, lambda q: rows, "", "")["answer"] == NO_DATA


def test_a_count_of_zero_is_still_an_answer():
    assert ask_graph("?", FakeLLM(GOOD, "None."), lambda q: [{"total": 0}], "", "")["answer"] == "None."


def test_a_failed_query_is_sent_back_with_its_error():
    calls = []

    def run(cypher):
        calls.append(cypher)
        if len(calls) == 1:
            raise RuntimeError("Variable `x` not defined")
        return [{"name": "Orion"}]

    llm = FakeLLM(GOOD, GOOD, "ok")
    assert ask_graph("?", llm, run, "", "")["answer"] == "ok"
    assert "Variable `x` not defined" in llm.prompts[1] and "MATCH (c:Customer)" in llm.prompts[1]


def test_it_gives_up_after_three_attempts():
    result = ask_graph("?", FakeLLM("no", "still no", "nope"), lambda q: [], "", "")
    assert "after 3 attempts" in result["error"] and "answer" not in result


@pytest.mark.parametrize("bad", [
    "MATCH (n) DETACH DELETE n", "MATCH (n) SET n.x = 1 RETURN n", "merge (n:Customer) return n",
    "CALL db.labels() YIELD label RETURN label", "LOAD CSV FROM 'http://x' AS row RETURN row",
    "MATCH (n) RETURN n; MATCH (m) RETURN m", "MATCH (n)",
])
def test_unsafe_or_incomplete_queries_are_rejected(bad):
    with pytest.raises(ValueError):
        check_cypher(bad)


def test_a_write_query_is_never_run():
    ran = []
    reply = json.dumps({"cypher": "MATCH (n) DETACH DELETE n RETURN 1"})
    assert "error" in ask_graph("?", FakeLLM(reply, reply, reply), ran.append, "", "")
    assert ran == []


@pytest.mark.parametrize("fine", [
    "MATCH (m:Material) WHERE m.material_name = 'Create Set; Delete' RETURN m.material_name",
    "MATCH (o:SalesOrder) RETURN o.created_date AS created, o.dataset AS dataset;",
])
def test_normal_queries_are_not_blocked(fine):
    check_cypher(fine)


@pytest.mark.parametrize("cypher, added", [
    ("MATCH (v:Vendor) RETURN v.country", True),               # "country" contains COUNT
    ("MATCH (v:Vendor) RETURN DISTINCT v.vendor_name;", True),
    ("MATCH (v:Vendor) RETURN v.rating LIMIT 5", False),
    ("MATCH (v:Vendor) WITH v LIMIT 5 MATCH (v)<--(m) RETURN m.material_name", True),
    ("MATCH (v:Vendor) RETURN 'return limit'", True),
])
def test_limit_is_added_only_when_the_result_has_none(cypher, added):
    assert with_limit(cypher).endswith(f"LIMIT {MAX_ROWS}") is added


@pytest.mark.parametrize("raw, expected", [
    ("Here you go:\n```json\n" + GOOD + "\n```", "MATCH (c:Customer) RETURN c.customer_name AS name"),
    ('{"cypher": "MATCH (n)\nRETURN n"}', "MATCH (n)\nRETURN n"),
    (r'{"cypher": "MATCH (n) WHERE n.x =~ \"a\d+\\.b\" RETURN n"}', r'MATCH (n) WHERE n.x =~ "a\d+\.b" RETURN n'),
])
def test_messy_llm_json_is_still_read(raw, expected):
    assert parse_llm_json(raw)["cypher"] == expected


@pytest.mark.parametrize("raw", ["", "I cannot help", "{}", '{"cypher": null}', '{"cypher": ""}'])
def test_useless_replies_raise(raw):
    with pytest.raises(ValueError):
        parse_llm_json(raw)
