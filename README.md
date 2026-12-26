# SAP Sales Knowledge Graph: ask business questions in plain English

[![CI](https://github.com/samhita18/sap-sales-knowledge-graph/actions/workflows/ci.yml/badge.svg)](https://github.com/samhita18/sap-sales-knowledge-graph/actions/workflows/ci.yml)

An LLM translates the question into a **Cypher** query, the query runs on a **Neo4j** knowledge graph of SAP-style sales data, and the LLM turns the returned rows into a short business answer. The app shows the question, the generated Cypher and the raw rows alongside the answer, so every answer can be checked.


## How it works

```
question ──► LLM writes Cypher (JSON) ──► read-only check ──► Neo4j ──► rows ──► LLM writes the answer from the rows
                  ▲                              │               │        │
                  └──── error sent back, up to 3 attempts ───────┘        └── no rows: "no matching records", no LLM call
```

- **Self-correcting queries:** if the JSON, the Cypher or the Neo4j run fails, the query and its error go back to the LLM, for up to 3 attempts in total.
- **Read-only:** a query that writes, deletes or calls procedures is rejected before it runs, and the database session is read-only as well.
- **Grounded answers:** the answer is written only from the rows Neo4j returned, and the query and rows are shown next to it. If there are no rows, the LLM is not asked, so it cannot make an answer up.
- **Interactive graph explorer:** click any node to load its neighbourhood (up to 4 hops), with a business-flow tree (customer → order → materials → vendors → invoice).

## The graph

| | |
|---|---|
| **Nodes** (2,655) | Customer (100), Vendor (50), Material (500), SalesOrder (1,000), Invoice (1,000), Region (5) |
| **Relationships** (6,840) | `PLACED` (customer → order), `CONTAINS` (order → material), `SUPPLIED_BY` (material → vendor), `GENERATED` (order → invoice), `LOCATED_IN` (customer → region) |

The data generator (`scripts/generate_data.py`, fixed seed) enforces business rules: a customer's tier drives the order value range, invoice payment status depends on order age, vendors only supply materials in their own category, and every invoice links to exactly one sales order.

## App tabs

**Query** (natural language → Cypher → answer) · **Graph** (interactive explorer) · **Schema** · **Workflow**

## Run

```bash
pip install -r requirements.txt
cp .env.example .env              # add your Neo4j (AuraDB free tier works) and Groq credentials
python scripts/generate_data.py   # optional: the CSVs are already in data/
python scripts/load_graph.py      # builds constraints and indexes, loads nodes and relationships, runs sample queries
streamlit run app.py
```

The default model is `openai/gpt-oss-120b` on Groq; set `GROQ_MODEL` in `.env` to use another one.

## Tests

```bash
pip install pytest
python -m pytest -q
```

30 tests check the query logic with a fake LLM and need no keys. 7 more run on a real Neo4j: they compare graph answers, including a four-hop question, with the same figures worked out from the CSV files. CI starts a Neo4j, loads the data and runs all 37. How often the LLM writes the right Cypher has not been measured.

## Files

```
app.py                     Streamlit app and graph explorer
pipeline.py                question → Cypher → checks → rows → answer
scripts/generate_data.py   synthetic SAP sales data (11 CSVs)
scripts/load_graph.py      Neo4j constraints, nodes, relationships, validation queries
data/                      generated CSVs
tests/                     logic tests and real-Neo4j tests
```

## Stack

Python · Neo4j (Cypher, AuraDB) · Groq (gpt-oss-120b) · Streamlit · vis.js · pandas

## Contact

[LinkedIn](https://linkedin.com/in/harisamhita) · hari.samhita18@gmail.com
