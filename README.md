# SAP Sales Knowledge Graph: ask business questions in plain English

Ask *"Which Platinum customers in South India have unpaid invoices?"* and get an answer. An LLM translates the question into a **Cypher** query, the query runs on a **Neo4j** knowledge graph of SAP-style sales data, and the LLM turns the returned rows into a short business answer. The app shows the question, the generated Cypher and the raw rows alongside the answer, so every answer can be checked.

*Proof of concept built during my AI internship. All data is synthetic, produced by the generator in this repo.*

## How it works

```
question ──► LLM writes Cypher (JSON) ──► Neo4j ──► rows ──► LLM writes the answer from the rows
                  ▲                         │
                  └── error fed back, retry ┘   (up to 3 attempts to get valid Cypher, plus 1 retry on a Neo4j execution error)
```

- **Self-correcting queries:** if the LLM's output isn't valid JSON or Cypher, or Neo4j rejects the query, the error message is sent back to the LLM to fix it.
- **Grounded answers:** the answer is written only from the rows Neo4j returned, and the query and rows are shown next to it.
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
streamlit run app1.py
```

`app1.py` is the current version (Groq, Llama 3.3 70B). `app.py` is the earlier version, which used the Claude API.

## Files

```
app1.py                    Streamlit app: NL → Cypher → Neo4j → answer, graph explorer
app.py                     earlier version (Claude API)
scripts/generate_data.py   synthetic SAP sales data (11 CSVs)
scripts/load_graph.py      Neo4j constraints, nodes, relationships, validation queries
data/                      generated CSVs
```

## Stack

Python · Neo4j (Cypher, AuraDB) · Groq (Llama 3.3 70B) · Streamlit · vis.js · pandas

## Contact

[LinkedIn](https://linkedin.com/in/harisamhita) · hari.samhita18@gmail.com
