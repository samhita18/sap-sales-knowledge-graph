"""Runs on a real Neo4j that scripts/load_graph.py has filled. Skipped unless NEO4J_TEST_URI is set.

Every sample question in the app has a hand-written query here. Its result is compared with the same figure worked
out from the CSV files in plain Python, which checks both the loaded graph and the query path.
"""
import csv
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

URI = os.getenv("NEO4J_TEST_URI")
pytestmark = pytest.mark.skipif(not URI, reason="set NEO4J_TEST_URI to a Neo4j filled by scripts/load_graph.py")


def rows(name):
    with open(ROOT / "data" / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def ask():
    from neo4j import READ_ACCESS, GraphDatabase

    from pipeline import ask_graph
    import json

    auth = (os.getenv("NEO4J_USER", "neo4j"), os.getenv("NEO4J_PASSWORD", "password"))
    with GraphDatabase.driver(URI, auth=auth) as driver:
        def run(cypher):
            with driver.session(default_access_mode=READ_ACCESS) as session:
                return session.execute_read(lambda tx: [r.data() for r in tx.run(cypher)])

        def ask(cypher):
            llm = iter([json.dumps({"cypher": cypher}), "answer"])
            result = ask_graph("q", lambda *_: next(llm), run, "", "")
            assert "error" not in result, result
            return result["results"]

        ask.run = run
        yield ask


@pytest.fixture(scope="module")
def data():
    customers = {c["customer_id"]: c for c in rows("customers")}
    orders = {o["order_id"]: o for o in rows("sales_orders")}
    return {
        "customers": customers, "orders": orders,
        "materials": {m["material_id"]: m for m in rows("materials")},
        "vendors": {v["vendor_id"]: v for v in rows("vendors")},
        "invoices": {i["invoice_id"]: i for i in rows("invoices")},
        "regions": {r["region_id"]: r["region_name"] for r in rows("regions")},
        "order_customer": {r["order_id"]: r["customer_id"] for r in rows("customer_order")},
        "customer_region": {r["customer_id"]: r["region_id"] for r in rows("customer_region")},
        "order_material": [(r["order_id"], r["material_id"]) for r in rows("order_material")],
        "material_vendor": [(r["material_id"], r["vendor_id"]) for r in rows("material_vendor")],
        "order_invoice": {r["order_id"]: r["invoice_id"] for r in rows("order_invoice")},
    }


def test_graph_size(ask):
    assert ask("MATCH (n) RETURN count(n) AS n") == [{"n": 2655}]
    assert ask("MATCH ()-[r]->() RETURN count(r) AS n") == [{"n": 6840}]


def test_revenue_by_region(ask, data):
    expected = defaultdict(float)
    for order, customer in data["order_customer"].items():
        expected[data["regions"][data["customer_region"][customer]]] += float(data["orders"][order]["order_value"])
    got = ask("MATCH (r:Region)<-[:LOCATED_IN]-(:Customer)-[:PLACED]->(o:SalesOrder) RETURN r.region_name AS region, sum(o.order_value) AS revenue")
    assert {g["region"]: g["revenue"] for g in got} == pytest.approx(dict(expected))


def test_average_order_value_by_tier(ask, data):
    values = defaultdict(list)
    for order, customer in data["order_customer"].items():
        values[data["customers"][customer]["customer_tier"]].append(float(data["orders"][order]["order_value"]))
    got = ask("MATCH (c:Customer)-[:PLACED]->(o:SalesOrder) RETURN c.customer_tier AS tier, avg(o.order_value) AS average")
    assert {g["tier"]: g["average"] for g in got} == pytest.approx({t: sum(v) / len(v) for t, v in values.items()})


def test_four_hop_question(ask, data):
    """Which vendors supplied products to customers in South India?"""
    south = {c for c, r in data["customer_region"].items() if data["regions"][r] == "South India"}
    orders = {o for o, c in data["order_customer"].items() if c in south}
    materials = {m for o, m in data["order_material"] if o in orders}
    expected = {v for m, v in data["material_vendor"] if m in materials}
    got = ask("""MATCH (:Region {region_name: 'South India'})<-[:LOCATED_IN]-(:Customer)-[:PLACED]->(:SalesOrder)
                 -[:CONTAINS]->(:Material)-[:SUPPLIED_BY]->(v:Vendor) RETURN DISTINCT v.vendor_id AS id""")
    assert {g["id"] for g in got} == expected and expected


def test_overdue_invoices_for_platinum_customers(ask, data):
    expected = {i for o, i in data["order_invoice"].items() if data["invoices"][i]["payment_status"] == "Overdue"
                and data["customers"][data["order_customer"][o]]["customer_tier"] == "Platinum"}
    got = ask("""MATCH (:Customer {customer_tier: 'Platinum'})-[:PLACED]->(:SalesOrder)-[:GENERATED]->(i:Invoice)
                 WHERE i.payment_status = 'Overdue' RETURN i.invoice_id AS id""")
    assert {g["id"] for g in got} == expected


def test_vendor_supplying_the_most_materials(ask, data):
    counts = Counter(v for _, v in data["material_vendor"])
    got = ask("MATCH (m:Material)-[:SUPPLIED_BY]->(v:Vendor) RETURN v.vendor_id AS id, count(m) AS n ORDER BY n DESC LIMIT 1")
    assert got[0]["n"] == max(counts.values()) == counts[got[0]["id"]]


def test_the_database_session_refuses_writes(ask):
    from neo4j.exceptions import Neo4jError
    with pytest.raises(Neo4jError):
        ask.run("CREATE (n:ShouldNotExist) RETURN n")
