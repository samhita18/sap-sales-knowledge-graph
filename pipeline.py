"""Question -> Cypher -> rows -> answer. No Streamlit in here, so it can be tested on its own."""

import json
import re

MAX_ROWS = 200        # cap when the generated query has no LIMIT
ROWS_FOR_LLM = 15     # rows shown to the LLM when it writes the answer
MAX_ATTEMPTS = 3

NO_DATA = "No matching records were found in the graph, so there is nothing to answer from."

WRITE_WORDS = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|LOAD\s+CSV|CALL)\b", re.IGNORECASE)
QUOTED = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`[^`]*`")


def parse_llm_json(raw: str) -> dict:
    """Read the {"cypher", "explanation"} object, even when the model wraps it in text or bad escapes."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError("The LLM did not return JSON")
    text = match.group()
    try:
        parsed = json.loads(text, strict=False)
    except json.JSONDecodeError:
        # A lone backslash inside a Cypher string is not a valid JSON escape: double it and try again
        parsed = json.loads(re.sub(r'\\(["\\/bfnrtu]?)', _escape, text), strict=False)
    if not isinstance(parsed, dict) or not str(parsed.get("cypher") or "").strip():
        raise ValueError("The LLM returned no Cypher query")
    return parsed


def _escape(match: re.Match) -> str:
    return match.group() if match.group(1) else "\\\\"


def check_cypher(cypher: str) -> None:
    """Allow read queries only. Text inside quotes is ignored, so a product called 'Create Set' is fine."""
    code = QUOTED.sub("''", cypher)
    found = WRITE_WORDS.search(code)
    if found:
        raise ValueError(f"Only read queries are allowed, but this one uses {found.group().upper()}")
    if not re.search(r"\bRETURN\b", code, re.IGNORECASE):
        raise ValueError("The query has no RETURN")
    if ";" in code.strip().rstrip(";"):
        raise ValueError("Only one query at a time is allowed")


def with_limit(cypher: str) -> str:
    """Add a LIMIT when the last RETURN has none. (A LIMIT inside an earlier WITH does not cap the result.)"""
    cypher = cypher.strip().rstrip(";").strip()
    last_return = QUOTED.sub(lambda m: "'" + "x" * (len(m.group()) - 2) + "'", cypher).upper().rfind("RETURN")
    if re.search(r"\bLIMIT\b", QUOTED.sub("''", cypher[last_return:]), re.IGNORECASE):
        return cypher
    return f"{cypher} LIMIT {MAX_ROWS}"


def ask_graph(question: str, call_llm, run_query, cypher_system: str, answer_system: str) -> dict:
    """call_llm(system, prompt, json_mode) -> str;  run_query(cypher) -> list of dicts."""
    cypher, explanation, error = "", "", ""
    for _ in range(MAX_ATTEMPTS):
        prompt = question
        if error:
            prompt += f"\n\nThe previous query failed.\nQuery: {cypher or '(none)'}\nError: {error}\nWrite a corrected query."
        try:
            reply = parse_llm_json(call_llm(cypher_system, prompt, True))
            cypher, explanation = reply["cypher"], reply.get("explanation", "")
            check_cypher(cypher)
            cypher = with_limit(cypher)
            rows = run_query(cypher)
            break
        except Exception as e:
            error = str(e)
    else:
        return {"question": question, "cypher": cypher, "explanation": explanation,
                "error": f"No working query after {MAX_ATTEMPTS} attempts: {error}"}

    result = {"question": question, "cypher": cypher, "explanation": explanation, "results": rows, "count": len(rows)}
    if not rows or all(value in (None, []) for row in rows for value in row.values()):
        # Never ask the LLM to write an answer from nothing: that is when it makes one up
        return {**result, "answer": NO_DATA}

    shown = rows[:ROWS_FOR_LLM]
    note = "" if len(shown) == len(rows) else f" (only the first {len(shown)} are shown; do not total or count them)"
    result["answer"] = call_llm(
        answer_system,
        f"Question: {question}\n\nCypher used:\n{cypher}\n\n"
        f"The query returned {len(rows)} rows{note}:\n{json.dumps(shown, indent=2, default=str)}\n\n"
        "Write the business answer.",
        False)
    return result
