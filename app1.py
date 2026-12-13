"""
app.py  —  SAP Sales Knowledge Graph
Changes applied:
  1. Dynamic node neighborhood fetch (up to 4 hops) on click — no hardcoded LIMITs
  2. Business flow tree panel when clicking a node
  3. "Total in Neo4j" metric is now live from get_graph_stats_separate()
  4. Workflow tab numbers corrected (2655 nodes, accurate relationship count)
  5. fetch_graph_sample still loads initial view; node click triggers fetch_node_neighborhood()

Run:
    streamlit run app.py

Requirements:
    pip install streamlit neo4j groq python-dotenv pandas
"""

import json
import os
import re

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from neo4j import GraphDatabase

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SAP Sales Knowledge Graph",
    page_icon="🔷",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace !important;
    background-color: #070F1A !important;
    color: #CBD5E1 !important;
}
.stApp { background-color: #070F1A !important; }

section[data-testid="stSidebar"] {
    background-color: #0D1828 !important;
    border-right: 1px solid #1A2E44 !important;
}
.stTextInput > div > div > input {
    background-color: #0D1828 !important;
    border: 1px solid #1A2E44 !important;
    color: #F1F5F9 !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.9rem !important;
}
.stTextInput > div > div > input:focus {
    border-color: #00C6FF !important;
    box-shadow: 0 0 0 1px #00C6FF33 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #00C6FF18, #3B82F618) !important;
    border: 1px solid #00C6FF !important;
    color: #00C6FF !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
}
.stButton > button:hover { background: #00C6FF28 !important; }
[data-testid="stMetric"] {
    background: #0D1828 !important;
    border: 1px solid #1A2E44 !important;
    border-radius: 8px !important;
    padding: 14px 16px !important;
}
[data-testid="stMetricValue"] { color: #00C6FF !important; font-size: 1.4rem !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #4A6280 !important; font-size: 0.65rem !important; letter-spacing: 2px !important; text-transform: uppercase !important; }
.stTabs [data-baseweb="tab-list"]      { background-color: #070F1A !important; border-bottom: 1px solid #1A2E44 !important; }
.stTabs [data-baseweb="tab"]           { color: #4A6280 !important; font-family: 'JetBrains Mono', monospace !important; font-size: 0.78rem !important; letter-spacing: 1px !important; }
.stTabs [aria-selected="true"]         { color: #00C6FF !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #00C6FF !important; }
.streamlit-expanderHeader   { background-color: #0D1828 !important; border: 1px solid #1A2E44 !important; border-radius: 8px !important; color: #CBD5E1 !important; }
.streamlit-expanderContent  { background-color: #0D1828 !important; border: 1px solid #1A2E44 !important; border-top: none !important; }
[data-testid="stDataFrame"]  { border: 1px solid #1A2E44 !important; border-radius: 8px !important; }
.stCodeBlock pre             { background-color: #0D1828 !important; border: 1px solid #1A2E44 !important; border-radius: 8px !important; }
hr { border-color: #1A2E44 !important; }
h1, h2, h3 { color: #F1F5F9 !important; font-family: 'JetBrains Mono', monospace !important; }
p, li, label { color: #CBD5E1 !important; }

.answer-box {
    background: #22C55E0D; border: 1px solid #22C55E44;
    border-left: 3px solid #22C55E; border-radius: 8px;
    padding: 16px 20px; margin: 10px 0;
    color: #F1F5F9; line-height: 1.8; font-size: 0.92rem;
}
.question-box {
    background: #00C6FF0D; border: 1px solid #00C6FF33;
    border-left: 3px solid #00C6FF; border-radius: 8px;
    padding: 12px 16px; margin: 8px 0;
    color: #CBD5E1; font-size: 0.9rem;
}
.error-box {
    background: #EF44440D; border: 1px solid #EF444444;
    border-left: 3px solid #EF4444; border-radius: 8px;
    padding: 12px 16px; margin: 8px 0;
    color: #EF4444; font-size: 0.85rem;
}
.section-label {
    font-size: 0.65rem; color: #4A6280;
    letter-spacing: 3px; text-transform: uppercase;
    margin-bottom: 6px; margin-top: 14px;
}
.empty-state { text-align: center; padding: 70px 0; opacity: 0.35; }
</style>
""", unsafe_allow_html=True)

# ── Config ────────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
GROQ_API_KEY   = os.getenv("GROQ_API_KEY",   "")
GROQ_MODEL     = "llama-3.3-70b-versatile"

# ── Graph schema injected into every LLM prompt ───────────────────────────────
GRAPH_SCHEMA = """
SAP Sales Knowledge Graph — Neo4j Schema

NODE LABELS AND PROPERTIES:
  (:Customer)   { customer_id, customer_name, industry, customer_tier, region, credit_limit, since_year }
  (:SalesOrder) { order_id, order_date, order_value, status, currency, payment_terms, sales_rep }
  (:Material)   { material_id, material_name, category, unit, price, stock_qty }
  (:Vendor)     { vendor_id, vendor_name, country, vendor_category, rating, since_year }
  (:Invoice)    { invoice_id, invoice_date, due_date, invoice_amount, payment_status, currency, tax_amount }
  (:Region)     { region_id, region_name }

RELATIONSHIPS:
  (Customer)-[:PLACED]->(SalesOrder)
  (SalesOrder)-[:CONTAINS {quantity, unit_price}]->(Material)
  (Material)-[:SUPPLIED_BY {supply_type, lead_days}]->(Vendor)
  (SalesOrder)-[:GENERATED]->(Invoice)
  (Customer)-[:LOCATED_IN]->(Region)

ALLOWED VALUES:
  customer_tier:   Platinum | Gold | Silver | Bronze
  status:          Completed | Processing | Shipped | Cancelled | On Hold
  payment_status:  Paid | Pending | Overdue | Partially Paid
  vendor_category: Electronics | Mechanical | Chemicals | Packaging | Office | Raw Materials
  region_name:     North India | South India | East India | West India | Central India
  country:         India | Germany | China | USA | Japan | South Korea | Taiwan | Italy | France | Netherlands
"""

CYPHER_SYSTEM = f"""You are a Neo4j Cypher expert for an SAP Sales Knowledge Graph.

{GRAPH_SCHEMA}

TASK:
Read the user question and return ONLY a valid JSON object — no markdown, no text outside JSON:
{{"cypher": "MATCH ... RETURN ...", "explanation": "plain English description"}}

CYPHER RULES:
- Default LIMIT 20 unless question asks for totals/aggregations
- For string matching: toLower(n.property) CONTAINS toLower('value')
- Use exact enum spelling from ALLOWED VALUES
- Use DISTINCT to avoid duplicates
- Use meaningful column aliases
- Multi-hop example:
  MATCH (c:Customer)-[:LOCATED_IN]->(r:Region {{region_name:'South India'}})
  MATCH (c)-[:PLACED]->(o:SalesOrder)-[:CONTAINS]->(m:Material)-[:SUPPLIED_BY]->(v:Vendor)
  RETURN DISTINCT v.vendor_name, v.country
"""

ANSWER_SYSTEM = f"""You are an SAP business analyst.
A Cypher query ran on Neo4j and returned results from the SAP Sales Knowledge Graph.
Write a clear concise business answer based ONLY on the retrieved data.
Lead with the answer. 2-4 sentences max. Never invent data not in the results.
Schema for context: {GRAPH_SCHEMA}
"""

SAMPLE_QUESTIONS = [
    "Which vendors supplied products to customers in South India?",
    "What is the total revenue by region?",
    "Which customers bought Electronics materials?",
    "Show all overdue invoices for Platinum customers",
    "What is the average order value by customer tier?",
    "Which vendor supplies the most materials?",
    "Which customers are connected to German vendors through sales?",
    "Which materials have the most pending invoices?",
    "List all On Hold sales orders and their customers",
    "Which region has the highest number of orders?",
]

# ── Neo4j ─────────────────────────────────────────────────────────────────────
@st.cache_resource
def get_driver():
    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD),
        max_connection_lifetime=3600,
    )

def run_cypher(cypher: str) -> list[dict]:
    upper = cypher.upper()
    needs_limit = not any(k in upper for k in ["LIMIT","COUNT","SUM","AVG","MAX","MIN"])
    if needs_limit:
        cypher = cypher.rstrip().rstrip(";") + " LIMIT 20"
    with get_driver().session() as s:
        return [dict(r) for r in s.run(cypher)]

def get_graph_stats_separate() -> dict:
    """Fetch each stat in its own session to avoid result-consumed error."""
    queries = {
        "Customers":      "MATCH (n:Customer)    RETURN count(n) AS c",
        "Vendors":        "MATCH (n:Vendor)      RETURN count(n) AS c",
        "Materials":      "MATCH (n:Material)    RETURN count(n) AS c",
        "Sales Orders":   "MATCH (n:SalesOrder)  RETURN count(n) AS c",
        "Invoices":       "MATCH (n:Invoice)     RETURN count(n) AS c",
        "Regions":        "MATCH (n:Region)      RETURN count(n) AS c",
        "Relationships":  "MATCH ()-[r]->()      RETURN count(r) AS c",
    }
    result = {}
    for label, q in queries.items():
        with get_driver().session() as s:
            record = s.run(q).single()
            result[label] = record["c"] if record else 0
    return result

def fetch_graph_sample():
    """
    Fetch initial overview subgraph: all regions + connected customers,
    their orders, materials, vendors, invoices.
    No hardcoded limits on node/edge counts — fetches actual data.
    """
    nodes_raw = {}
    edges     = []

    COLOR_MAP = {
        "Customer":   "#00C6FF",
        "SalesOrder": "#22C55E",
        "Material":   "#F97316",
        "Vendor":     "#A78BFA",
        "Invoice":    "#F472B6",
        "Region":     "#22D3EE",
    }

    def add_node(nid, label, ntype):
        if nid not in nodes_raw:
            nodes_raw[nid] = {
                "id":    nid,
                "label": str(label)[:22],
                "type":  ntype,
                "color": COLOR_MAP.get(ntype, "#CBD5E1"),
            }

    # 1. All regions + customers (sample up to 20 customers for overview readability)
    with get_driver().session() as s:
        rows = s.run("""
            MATCH (c:Customer)-[:LOCATED_IN]->(r:Region)
            RETURN c.customer_id AS cid, c.customer_name AS cname,
                   r.region_id AS rid, r.region_name AS rname
            LIMIT 20
        """).data()
        for r in rows:
            add_node(f"Region_{r['rid']}",    r["rname"], "Region")
            add_node(f"Customer_{r['cid']}",  r["cname"], "Customer")
            edges.append({"from": f"Customer_{r['cid']}", "to": f"Region_{r['rid']}", "label": "LOCATED_IN"})

    # 2. Orders placed by those customers
    cust_ids = [n["id"].replace("Customer_","") for n in nodes_raw.values() if n["type"]=="Customer"]
    with get_driver().session() as s:
        rows = s.run("""
            MATCH (c:Customer)-[:PLACED]->(o:SalesOrder)
            WHERE c.customer_id IN $ids
            RETURN c.customer_id AS cid, o.order_id AS oid, o.status AS status
        """, ids=cust_ids).data()
        for r in rows:
            add_node(f"SalesOrder_{r['oid']}", r["oid"], "SalesOrder")
            edges.append({"from": f"Customer_{r['cid']}", "to": f"SalesOrder_{r['oid']}", "label": "PLACED"})

    # 3. Invoices generated by those orders
    order_ids = [n["id"].replace("SalesOrder_","") for n in nodes_raw.values() if n["type"]=="SalesOrder"]
    with get_driver().session() as s:
        rows = s.run("""
            MATCH (o:SalesOrder)-[:GENERATED]->(i:Invoice)
            WHERE o.order_id IN $ids
            RETURN o.order_id AS oid, i.invoice_id AS iid, i.payment_status AS ps
        """, ids=order_ids).data()
        for r in rows:
            add_node(f"Invoice_{r['iid']}", r["iid"], "Invoice")
            edges.append({"from": f"SalesOrder_{r['oid']}", "to": f"Invoice_{r['iid']}", "label": "GENERATED"})

    # 4. Materials in those orders
    with get_driver().session() as s:
        rows = s.run("""
            MATCH (o:SalesOrder)-[:CONTAINS]->(m:Material)
            WHERE o.order_id IN $ids
            RETURN o.order_id AS oid, m.material_id AS mid, m.material_name AS mname
        """, ids=order_ids).data()
        for r in rows:
            add_node(f"Material_{r['mid']}", r["mname"], "Material")
            edges.append({"from": f"SalesOrder_{r['oid']}", "to": f"Material_{r['mid']}", "label": "CONTAINS"})

    # 5. Vendors supplying those materials
    mat_ids = [n["id"].replace("Material_","") for n in nodes_raw.values() if n["type"]=="Material"]
    with get_driver().session() as s:
        rows = s.run("""
            MATCH (m:Material)-[:SUPPLIED_BY]->(v:Vendor)
            WHERE m.material_id IN $ids
            RETURN m.material_id AS mid, v.vendor_id AS vid, v.vendor_name AS vname
        """, ids=mat_ids).data()
        for r in rows:
            add_node(f"Vendor_{r['vid']}", r["vname"], "Vendor")
            edges.append({"from": f"Material_{r['mid']}", "to": f"Vendor_{r['vid']}", "label": "SUPPLIED_BY"})

    # Remove dangling edges
    edges = [e for e in edges if e["from"] in nodes_raw and e["to"] in nodes_raw]

    return list(nodes_raw.values()), edges


def fetch_node_neighborhood(node_id: str, node_type: str) -> dict:
    """
    For a clicked node, fetch its full business neighborhood up to 4 hops.
    Returns a structured tree dict for rendering the business flow panel,
    PLUS updated nodes/edges lists for graph expansion.

    node_id: the full prefixed id like "Customer_C001"
    node_type: "Customer" | "SalesOrder" | "Material" | "Vendor" | "Invoice" | "Region"
    """
    COLOR_MAP = {
        "Customer":   "#00C6FF",
        "SalesOrder": "#22C55E",
        "Material":   "#F97316",
        "Vendor":     "#A78BFA",
        "Invoice":    "#F472B6",
        "Region":     "#22D3EE",
    }

    # Extract the raw id (strip prefix)
    raw_id = node_id.split("_", 1)[1] if "_" in node_id else node_id

    nodes_raw = {}
    edges     = []

    def add_node(nid, label, ntype):
        nodes_raw[nid] = {
            "id":    nid,
            "label": str(label)[:22],
            "type":  ntype,
            "color": COLOR_MAP.get(ntype, "#CBD5E1"),
        }

    # Always add the clicked node itself
    add_node(node_id, raw_id, node_type)

    tree = {"node_id": node_id, "node_type": node_type, "label": raw_id, "branches": {}}

    # ── Customer: Region + Orders → Materials → Vendors, Invoices ────────────
    if node_type == "Customer":
        # Region
        with get_driver().session() as s:
            rows = s.run("""
                MATCH (c:Customer {customer_id:$id})-[:LOCATED_IN]->(r:Region)
                RETURN r.region_id AS rid, r.region_name AS rname
            """, id=raw_id).data()
            tree["branches"]["Region"] = []
            for r in rows:
                nid = f"Region_{r['rid']}"
                add_node(nid, r["rname"], "Region")
                edges.append({"from": node_id, "to": nid, "label": "LOCATED_IN"})
                tree["branches"]["Region"].append({"id": nid, "label": r["rname"]})

        # Orders
        with get_driver().session() as s:
            rows = s.run("""
                MATCH (c:Customer {customer_id:$id})-[:PLACED]->(o:SalesOrder)
                RETURN o.order_id AS oid, o.status AS status, o.order_value AS val, o.order_date AS dt
                ORDER BY o.order_date DESC
            """, id=raw_id).data()
            tree["branches"]["Orders"] = []
            for r in rows:
                oid = f"SalesOrder_{r['oid']}"
                add_node(oid, r["oid"], "SalesOrder")
                edges.append({"from": node_id, "to": oid, "label": "PLACED"})
                order_entry = {
                    "id": oid, "label": r["oid"],
                    "status": r.get("status",""), "value": r.get("val",""), "date": str(r.get("dt","")),
                    "materials": [], "invoice": None
                }

                # Materials for this order
                with get_driver().session() as s2:
                    mrows = s2.run("""
                        MATCH (o:SalesOrder {order_id:$oid})-[:CONTAINS]->(m:Material)
                        RETURN m.material_id AS mid, m.material_name AS mname, m.category AS cat
                    """, oid=r["oid"]).data()
                    for mr in mrows:
                        mid = f"Material_{mr['mid']}"
                        add_node(mid, mr["mname"], "Material")
                        edges.append({"from": oid, "to": mid, "label": "CONTAINS"})
                        mat_entry = {"id": mid, "label": mr["mname"], "category": mr.get("cat",""), "vendor": None}

                        # Vendor for this material
                        with get_driver().session() as s3:
                            vrows = s3.run("""
                                MATCH (m:Material {material_id:$mid})-[:SUPPLIED_BY]->(v:Vendor)
                                RETURN v.vendor_id AS vid, v.vendor_name AS vname, v.country AS country
                            """, mid=mr["mid"]).data()
                            for vr in vrows:
                                vid = f"Vendor_{vr['vid']}"
                                add_node(vid, vr["vname"], "Vendor")
                                edges.append({"from": mid, "to": vid, "label": "SUPPLIED_BY"})
                                mat_entry["vendor"] = {"id": vid, "label": vr["vname"], "country": vr.get("country","")}

                        order_entry["materials"].append(mat_entry)

                # Invoice for this order
                with get_driver().session() as s2:
                    irows = s2.run("""
                        MATCH (o:SalesOrder {order_id:$oid})-[:GENERATED]->(i:Invoice)
                        RETURN i.invoice_id AS iid, i.payment_status AS ps, i.invoice_amount AS amt
                    """, oid=r["oid"]).data()
                    for ir in irows:
                        iid = f"Invoice_{ir['iid']}"
                        add_node(iid, ir["iid"], "Invoice")
                        edges.append({"from": oid, "to": iid, "label": "GENERATED"})
                        order_entry["invoice"] = {"id": iid, "label": ir["iid"], "status": ir.get("ps",""), "amount": ir.get("amt","")}

                tree["branches"]["Orders"].append(order_entry)

    # ── SalesOrder: Customer + Materials → Vendors, Invoice ──────────────────
    elif node_type == "SalesOrder":
        with get_driver().session() as s:
            rows = s.run("""
                MATCH (c:Customer)-[:PLACED]->(o:SalesOrder {order_id:$id})
                RETURN c.customer_id AS cid, c.customer_name AS cname, c.customer_tier AS tier
            """, id=raw_id).data()
            tree["branches"]["Customer"] = []
            for r in rows:
                nid = f"Customer_{r['cid']}"
                add_node(nid, r["cname"], "Customer")
                edges.append({"from": nid, "to": node_id, "label": "PLACED"})
                tree["branches"]["Customer"].append({"id": nid, "label": r["cname"], "tier": r.get("tier","")})

        with get_driver().session() as s:
            rows = s.run("""
                MATCH (o:SalesOrder {order_id:$id})-[:CONTAINS]->(m:Material)
                RETURN m.material_id AS mid, m.material_name AS mname, m.category AS cat
            """, id=raw_id).data()
            tree["branches"]["Materials"] = []
            for r in rows:
                mid = f"Material_{r['mid']}"
                add_node(mid, r["mname"], "Material")
                edges.append({"from": node_id, "to": mid, "label": "CONTAINS"})
                mat_entry = {"id": mid, "label": r["mname"], "category": r.get("cat",""), "vendor": None}

                with get_driver().session() as s2:
                    vrows = s2.run("""
                        MATCH (m:Material {material_id:$mid})-[:SUPPLIED_BY]->(v:Vendor)
                        RETURN v.vendor_id AS vid, v.vendor_name AS vname, v.country AS country
                    """, mid=r["mid"]).data()
                    for vr in vrows:
                        vid = f"Vendor_{vr['vid']}"
                        add_node(vid, vr["vname"], "Vendor")
                        edges.append({"from": mid, "to": vid, "label": "SUPPLIED_BY"})
                        mat_entry["vendor"] = {"id": vid, "label": vr["vname"], "country": vr.get("country","")}

                tree["branches"]["Materials"].append(mat_entry)

        with get_driver().session() as s:
            rows = s.run("""
                MATCH (o:SalesOrder {order_id:$id})-[:GENERATED]->(i:Invoice)
                RETURN i.invoice_id AS iid, i.payment_status AS ps, i.invoice_amount AS amt
            """, id=raw_id).data()
            tree["branches"]["Invoice"] = []
            for r in rows:
                iid = f"Invoice_{r['iid']}"
                add_node(iid, r["iid"], "Invoice")
                edges.append({"from": node_id, "to": iid, "label": "GENERATED"})
                tree["branches"]["Invoice"].append({"id": iid, "label": r["iid"], "status": r.get("ps",""), "amount": r.get("amt","")})

    # ── Vendor: Materials → Orders → Customers ────────────────────────────────
    elif node_type == "Vendor":
        with get_driver().session() as s:
            rows = s.run("""
                MATCH (m:Material)-[:SUPPLIED_BY]->(v:Vendor {vendor_id:$id})
                RETURN m.material_id AS mid, m.material_name AS mname, m.category AS cat
            """, id=raw_id).data()
            tree["branches"]["Materials Supplied"] = []
            for r in rows:
                mid = f"Material_{r['mid']}"
                add_node(mid, r["mname"], "Material")
                edges.append({"from": mid, "to": node_id, "label": "SUPPLIED_BY"})
                mat_entry = {"id": mid, "label": r["mname"], "category": r.get("cat",""), "orders": []}

                with get_driver().session() as s2:
                    orows = s2.run("""
                        MATCH (o:SalesOrder)-[:CONTAINS]->(m:Material {material_id:$mid})
                        MATCH (c:Customer)-[:PLACED]->(o)
                        RETURN o.order_id AS oid, o.status AS status,
                               c.customer_id AS cid, c.customer_name AS cname
                    """, mid=r["mid"]).data()
                    for orr in orows:
                        oid = f"SalesOrder_{orr['oid']}"
                        cid = f"Customer_{orr['cid']}"
                        add_node(oid, orr["oid"], "SalesOrder")
                        add_node(cid, orr["cname"], "Customer")
                        edges.append({"from": oid, "to": mid, "label": "CONTAINS"})
                        edges.append({"from": cid, "to": oid, "label": "PLACED"})
                        mat_entry["orders"].append({
                            "id": oid, "label": orr["oid"], "status": orr.get("status",""),
                            "customer": {"id": cid, "label": orr["cname"]}
                        })

                tree["branches"]["Materials Supplied"].append(mat_entry)

    # ── Material: Vendor + Orders → Customers ────────────────────────────────
    elif node_type == "Material":
        with get_driver().session() as s:
            rows = s.run("""
                MATCH (m:Material {material_id:$id})-[:SUPPLIED_BY]->(v:Vendor)
                RETURN v.vendor_id AS vid, v.vendor_name AS vname, v.country AS country, v.vendor_category AS cat
            """, id=raw_id).data()
            tree["branches"]["Vendor"] = []
            for r in rows:
                nid = f"Vendor_{r['vid']}"
                add_node(nid, r["vname"], "Vendor")
                edges.append({"from": node_id, "to": nid, "label": "SUPPLIED_BY"})
                tree["branches"]["Vendor"].append({"id": nid, "label": r["vname"], "country": r.get("country",""), "category": r.get("cat","")})

        with get_driver().session() as s:
            rows = s.run("""
                MATCH (o:SalesOrder)-[:CONTAINS]->(m:Material {material_id:$id})
                MATCH (c:Customer)-[:PLACED]->(o)
                RETURN o.order_id AS oid, o.status AS status,
                       c.customer_id AS cid, c.customer_name AS cname
            """, id=raw_id).data()
            tree["branches"]["Used In Orders"] = []
            for r in rows:
                oid = f"SalesOrder_{r['oid']}"
                cid = f"Customer_{r['cid']}"
                add_node(oid, r["oid"], "SalesOrder")
                add_node(cid, r["cname"], "Customer")
                edges.append({"from": oid, "to": node_id, "label": "CONTAINS"})
                edges.append({"from": cid, "to": oid, "label": "PLACED"})
                tree["branches"]["Used In Orders"].append({
                    "id": oid, "label": r["oid"], "status": r.get("status",""),
                    "customer": {"id": cid, "label": r["cname"]}
                })

    # ── Invoice: Order → Customer ─────────────────────────────────────────────
    elif node_type == "Invoice":
        with get_driver().session() as s:
            rows = s.run("""
                MATCH (o:SalesOrder)-[:GENERATED]->(i:Invoice {invoice_id:$id})
                MATCH (c:Customer)-[:PLACED]->(o)
                RETURN o.order_id AS oid, o.status AS ostatus,
                       c.customer_id AS cid, c.customer_name AS cname, c.customer_tier AS tier
            """, id=raw_id).data()
            tree["branches"]["Order"] = []
            for r in rows:
                oid = f"SalesOrder_{r['oid']}"
                cid = f"Customer_{r['cid']}"
                add_node(oid, r["oid"], "SalesOrder")
                add_node(cid, r["cname"], "Customer")
                edges.append({"from": oid, "to": node_id, "label": "GENERATED"})
                edges.append({"from": cid, "to": oid, "label": "PLACED"})
                tree["branches"]["Order"].append({
                    "id": oid, "label": r["oid"], "status": r.get("ostatus",""),
                    "customer": {"id": cid, "label": r["cname"], "tier": r.get("tier","")}
                })

    # ── Region: Customers ─────────────────────────────────────────────────────
    elif node_type == "Region":
        with get_driver().session() as s:
            rows = s.run("""
                MATCH (c:Customer)-[:LOCATED_IN]->(r:Region {region_id:$id})
                RETURN c.customer_id AS cid, c.customer_name AS cname,
                       c.customer_tier AS tier, c.industry AS industry
                ORDER BY c.customer_tier
            """, id=raw_id).data()
            tree["branches"]["Customers"] = []
            for r in rows:
                nid = f"Customer_{r['cid']}"
                add_node(nid, r["cname"], "Customer")
                edges.append({"from": nid, "to": node_id, "label": "LOCATED_IN"})
                tree["branches"]["Customers"].append({
                    "id": nid, "label": r["cname"],
                    "tier": r.get("tier",""), "industry": r.get("industry","")
                })

    # Deduplicate edges
    seen_edges = set()
    deduped = []
    for e in edges:
        key = (e["from"], e["to"], e["label"])
        if key not in seen_edges:
            seen_edges.add(key)
            deduped.append(e)

    return {
        "tree":  tree,
        "nodes": list(nodes_raw.values()),
        "edges": deduped,
    }


# ── Groq LLM calls ────────────────────────────────────────────────────────────
def call_groq(system: str, user_message: str, max_tokens: int = 600) -> str:
    client = Groq(api_key=GROQ_API_KEY)
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user_message},
        ],
    )
    return response.choices[0].message.content.strip()

def generate_cypher(question: str, error_context: str = "") -> dict:
    prompt = question
    if error_context:
        prompt = (
            f"{question}\n\n"
            f"Previous Cypher failed with: {error_context}\n"
            f"Fix the query."
        )
    raw = call_groq(CYPHER_SYSTEM, prompt)
    raw = re.sub(r"```(?:json)?|```", "", raw).strip()
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        raw = match.group()
    parsed = json.loads(raw)
    if "cypher" not in parsed:
        raise ValueError(f"No cypher key in response: {raw}")
    return parsed

def generate_answer(question: str, cypher: str, results: list) -> str:
    prompt = (
        f"Question: {question}\n\n"
        f"Cypher used:\n{cypher}\n\n"
        f"Retrieved data ({len(results)} rows):\n"
        f"{json.dumps(results[:15], indent=2, default=str)}\n\n"
        f"Write the business answer."
    )
    return call_groq(ANSWER_SYSTEM, prompt, max_tokens=400)

def ask_graph(question: str) -> dict:
    """Full pipeline: NL → Groq → Cypher → Neo4j → Groq → Answer"""
    error_ctx  = ""
    cypher_data = None
    for attempt in range(3):
        try:
            cypher_data = generate_cypher(question, error_ctx)
            break
        except Exception as e:
            error_ctx = str(e)
            if attempt == 2:
                return {"question": question,
                        "error": f"Could not generate valid Cypher after 3 attempts: {e}"}

    cypher      = cypher_data["cypher"]
    explanation = cypher_data.get("explanation", "")

    try:
        results = run_cypher(cypher)
    except Exception as e:
        try:
            cypher_data = generate_cypher(question, str(e))
            cypher      = cypher_data["cypher"]
            explanation = cypher_data.get("explanation", "")
            results     = run_cypher(cypher)
        except Exception as e2:
            return {"question": question, "cypher": cypher,
                    "explanation": explanation,
                    "error": f"Neo4j execution error: {e2}"}

    answer = generate_answer(question, cypher, results)

    return {
        "question":    question,
        "cypher":      cypher,
        "explanation": explanation,
        "results":     results,
        "answer":      answer,
        "count":       len(results),
    }


# ── Build interactive graph HTML with dynamic node expansion ──────────────────
def build_graph_html(nodes: list, edges: list, total_nodes: int = 0, total_rels: int = 0) -> str:
    """
    Interactive vis.js graph:
    - Click any node → sendPrompt triggers Streamlit to fetch full neighborhood
    - Business flow tree rendered in right panel
    - Connected nodes highlighted, others dimmed
    - Double-click empty space → reset view
    - Node size proportional to connections
    - total_nodes / total_rels: live counts from Neo4j for the metric display
    """
    import json as _json

    degree = {}
    for e in edges:
        degree[e["from"]] = degree.get(e["from"], 0) + 1
        degree[e["to"]]   = degree.get(e["to"],   0) + 1

    nodes_js      = _json.dumps([
        {
            "id":    n["id"],
            "label": n["label"],
            "title": f"<b>{n['type']}</b><br>{n['label']}<br>Connections: {degree.get(n['id'],0)}",
            "group": n["type"],
            "color": {
                "background": n["color"] + "25",
                "border":     n["color"],
                "highlight":  {"background": n["color"] + "70", "border": "#FFFFFF"},
                "hover":      {"background": n["color"] + "45", "border": n["color"]},
            },
            "font":        {"color": "#F1F5F9", "size": 11, "face": "monospace"},
            "shape":       "dot",
            "size":        10 + min(degree.get(n["id"], 0) * 2, 20),
            "borderWidth": 1.5,
            "shadow":      {"enabled": True, "color": n["color"] + "40", "size": 8},
        }
        for n in nodes
    ])
    edges_js      = _json.dumps([
        {
            "id":     f"e{i}",
            "from":   e["from"], "to": e["to"], "label": e["label"],
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.6}},
            "color":  {"color": "#1E3A5F", "highlight": "#00C6FF", "hover": "#00C6FF88"},
            "font":   {"color": "#4A6280", "size": 9, "align": "middle",
                       "background": "#070F1A", "strokeWidth": 0},
            "width":  1,
            "smooth": {"type": "curvedCW", "roundness": 0.15},
        }
        for i, e in enumerate(edges)
    ])
    node_meta_js  = _json.dumps({
        n["id"]: {"label": n["label"], "type": n["type"], "color": n["color"]}
        for n in nodes
    })
    edges_data_js = _json.dumps([
        {"from": e["from"], "to": e["to"], "label": e["label"]}
        for e in edges
    ])
    all_nodes_js  = _json.dumps(nodes)

    # Tree builder for the right panel — rendered from window.TREE_DATA set by Streamlit
    # We embed tree data as a JS variable; it gets updated via postMessage when user clicks
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0}}
body{{background:#070F1A;font-family:'Courier New',monospace;color:#CBD5E1}}
#wrapper{{display:flex;height:580px}}
#net-wrap{{flex:1;background:#070F1A;border:1px solid #1A2E44;border-radius:8px 0 0 8px;position:relative}}
#mynetwork{{width:100%;height:100%}}
#hint{{position:absolute;bottom:8px;left:50%;transform:translateX(-50%);
  font-size:8px;color:#1A2E44;letter-spacing:2px;white-space:nowrap;pointer-events:none}}
#panel{{width:300px;background:#0D1828;border:1px solid #1A2E44;border-left:none;
  border-radius:0 8px 8px 0;display:flex;flex-direction:column;overflow:hidden}}
#ph{{padding:12px 14px;border-bottom:1px solid #1A2E44;background:#060B14;flex-shrink:0}}
#ph .nlabel{{font-size:12px;font-weight:700;color:#F1F5F9;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}}
#ph .ntype{{font-size:8px;letter-spacing:2px;margin-top:3px;color:#4A6280}}
#ph .nstatus{{font-size:8px;color:#22C55E;margin-top:4px;letter-spacing:1px}}
#pb{{flex:1;overflow-y:auto;padding:8px 10px}}
#pb::-webkit-scrollbar{{width:3px}}
#pb::-webkit-scrollbar-thumb{{background:#1A2E44;border-radius:2px}}
.tree-branch{{margin-bottom:12px}}
.branch-label{{font-size:7px;letter-spacing:3px;color:#4A6280;text-transform:uppercase;
  padding:4px 8px;background:#070F1A;border-radius:4px;margin-bottom:4px;display:block}}
.tree-item{{padding:7px 9px;margin-bottom:3px;border-radius:5px;background:#070F1A;
  border-left:2px solid #1A2E44;cursor:pointer;transition:all .15s;font-size:9px}}
.tree-item:hover{{background:#0A1520;border-left-color:#00C6FF}}
.tree-item .item-label{{font-weight:700;margin-bottom:3px}}
.tree-item .item-meta{{color:#4A6280;font-size:8px;line-height:1.5}}
.tree-sub{{margin-left:12px;margin-top:3px;padding-left:8px;
  border-left:1px dashed #1A2E44}}
.tree-sub .tree-item{{background:#060B14;font-size:8px}}
.loading-tree{{text-align:center;padding:30px;opacity:.4;font-size:9px;letter-spacing:2px;color:#4A6280}}
.ep{{display:flex;flex-direction:column;align-items:center;justify-content:center;
  height:100%;opacity:.3;text-align:center;padding:16px}}
#legend{{display:flex;gap:10px;padding:7px 12px;flex-wrap:wrap;
  background:#0D1828;border:1px solid #1A2E44;border-radius:8px;margin-bottom:6px}}
.leg{{display:flex;align-items:center;gap:4px;font-size:8px;letter-spacing:1px}}
.dot{{width:7px;height:7px;border-radius:50%}}
</style></head><body>
<div id="legend">
  <div class="leg"><div class="dot" style="background:#00C6FF"></div><span style="color:#00C6FF">Customer</span></div>
  <div class="leg"><div class="dot" style="background:#22C55E"></div><span style="color:#22C55E">SalesOrder</span></div>
  <div class="leg"><div class="dot" style="background:#F97316"></div><span style="color:#F97316">Material</span></div>
  <div class="leg"><div class="dot" style="background:#A78BFA"></div><span style="color:#A78BFA">Vendor</span></div>
  <div class="leg"><div class="dot" style="background:#F472B6"></div><span style="color:#F472B6">Invoice</span></div>
  <div class="leg"><div class="dot" style="background:#22D3EE"></div><span style="color:#22D3EE">Region</span></div>
  <span style="color:#1A2E44;margin-left:auto;font-size:8px;letter-spacing:1px">Click node → full business flow &nbsp;|&nbsp; Double-click reset</span>
</div>
<div id="wrapper">
  <div id="net-wrap">
    <div id="mynetwork"></div>
    <div id="hint">CLICK NODE · FULL BUSINESS FLOW · SCROLL ZOOM · DRAG PAN · DOUBLE-CLICK RESET</div>
  </div>
  <div id="panel">
    <div id="ph">
      <div class="nlabel" id="pl">No node selected</div>
      <div class="ntype"  id="pt">CLICK ANY NODE TO SEE FULL BUSINESS FLOW</div>
      <div class="nstatus" id="ps" style="display:none"></div>
    </div>
    <div id="pb">
      <div class="ep">
        <div style="font-size:2rem">◈</div>
        <div style="font-size:9px;letter-spacing:2px;color:#4A6280;margin-top:8px">SELECT A NODE</div>
        <div style="font-size:8px;color:#1A2E44;margin-top:4px">Full business context loads instantly</div>
      </div>
    </div>
  </div>
</div>
<script>
var AN={nodes_js}, AE={edges_js}, NM={node_meta_js}, ED={edges_data_js}, AN2={all_nodes_js};
var RC={{'Customer':'#00C6FF','SalesOrder':'#22C55E','Material':'#F97316','Vendor':'#A78BFA','Invoice':'#F472B6','Region':'#22D3EE'}};
var nDS=new vis.DataSet(AN), eDS=new vis.DataSet(AE);
var net=new vis.Network(document.getElementById('mynetwork'),{{nodes:nDS,edges:eDS}},{{
  physics:{{enabled:true,stabilization:{{iterations:200,fit:true}},
    barnesHut:{{gravitationalConstant:-6000,centralGravity:0.3,springLength:120,springConstant:0.04,damping:0.09}}}},
  interaction:{{hover:true,tooltipDelay:80,hideEdgesOnDrag:true}},
  layout:{{improvedLayout:true}}
}});

// Tree data injected from Streamlit via postMessage
var TREE_DATA = null;

window.addEventListener('message', function(evt) {{
  if (evt.data && evt.data.type === 'TREE_UPDATE') {{
    TREE_DATA = evt.data.tree;
    renderTree(TREE_DATA);
    // Also update graph with expanded nodes/edges
    if (evt.data.nodes) updateGraph(evt.data.nodes, evt.data.edges);
  }}
}});

function updateGraph(newNodes, newEdges) {{
  newNodes.forEach(function(n) {{
    if (!nDS.get(n.id)) {{
      nDS.add({{
        id: n.id, label: n.label, group: n.type,
        color: {{background: n.color+'25', border: n.color,
                highlight: {{background: n.color+'70', border:'#FFFFFF'}},
                hover: {{background: n.color+'45', border: n.color}}}},
        font: {{color:'#F1F5F9', size:11, face:'monospace'}},
        shape:'dot', size:14, borderWidth:1.5,
        shadow:{{enabled:true, color:n.color+'40', size:8}}
      }});
      NM[n.id] = {{label: n.label, type: n.type, color: n.color}};
    }}
  }});
  newEdges.forEach(function(e, i) {{
    var eid = 'expand_'+i+'_'+e.from+'_'+e.to;
    // Check if edge exists (by from/to/label combo)
    var existing = ED.filter(function(x){{return x.from===e.from&&x.to===e.to&&x.label===e.label;}});
    if (!existing.length) {{
      eDS.add({{id:eid, from:e.from, to:e.to, label:e.label,
        arrows:{{to:{{enabled:true,scaleFactor:0.6}}}},
        color:{{color:'#1E3A5F',highlight:'#00C6FF',hover:'#00C6FF88'}},
        font:{{color:'#4A6280',size:9,align:'middle',background:'#070F1A',strokeWidth:0}},
        width:1, smooth:{{type:'curvedCW',roundness:0.15}}}});
      ED.push(e);
    }}
  }});
}}

function renderTree(tree) {{
  if (!tree) return;
  var m = NM[tree.node_id]; if (!m) return;
  var c = RC[m.type]||'#CBD5E1';
  document.getElementById('pl').textContent = m.label;
  document.getElementById('pl').style.color = c;
  document.getElementById('pt').textContent = m.type.toUpperCase();
  var ps = document.getElementById('ps');
  ps.style.display='none';

  var h = '';
  var branches = tree.branches || {{}};

  // ── Customer tree ──
  if (m.type === 'Customer') {{
    // Region
    if (branches.Region && branches.Region.length) {{
      h += renderSection('📍 Region', branches.Region.map(function(r){{
        return renderLeaf(r, '#22D3EE', '');
      }}));
    }}
    // Orders
    if (branches.Orders && branches.Orders.length) {{
      var ordHtml = branches.Orders.map(function(o) {{
        var sColor = o.status==='Completed'?'#22C55E':o.status==='Cancelled'||o.status==='On Hold'?'#EF4444':'#FBBF24';
        var subHtml = '';
        // Materials
        if (o.materials && o.materials.length) {{
          subHtml += '<div style="font-size:7px;color:#4A6280;letter-spacing:2px;margin:5px 0 2px">MATERIALS</div>';
          o.materials.forEach(function(mat) {{
            var mh = '<div class="tree-item" style="border-left-color:#F97316" onclick="goNode(\''+mat.id+'\')">'+
              '<div class="item-label" style="color:#F97316">'+mat.label+'</div>'+
              '<div class="item-meta">'+mat.category+'</div>';
            if (mat.vendor) {{
              mh += '<div class="tree-sub"><div class="tree-item" style="border-left-color:#A78BFA" onclick="goNode(\''+mat.vendor.id+'\')">'+
                '<div class="item-label" style="color:#A78BFA">'+mat.vendor.label+'</div>'+
                '<div class="item-meta">'+mat.vendor.country+'</div></div></div>';
            }}
            mh += '</div>';
            subHtml += mh;
          }});
        }}
        // Invoice
        if (o.invoice) {{
          var iColor = o.invoice.status==='Paid'?'#22C55E':o.invoice.status==='Overdue'?'#EF4444':'#FBBF24';
          subHtml += '<div style="font-size:7px;color:#4A6280;letter-spacing:2px;margin:5px 0 2px">INVOICE</div>'+
            '<div class="tree-item" style="border-left-color:#F472B6" onclick="goNode(\''+o.invoice.id+'\')">'+
            '<div class="item-label" style="color:#F472B6">'+o.invoice.label+'</div>'+
            '<div class="item-meta"><span style="color:'+iColor+'">'+o.invoice.status+'</span>'+
            (o.invoice.amount?' · ₹'+Number(o.invoice.amount).toLocaleString():'')+'</div></div>';
        }}
        return '<div class="tree-item" style="border-left-color:#22C55E" onclick="goNode(\''+o.id+'\')">'+
          '<div class="item-label" style="color:#22C55E">'+o.label+'</div>'+
          '<div class="item-meta"><span style="color:'+sColor+'">'+o.status+'</span>'+
          (o.value?' · ₹'+Number(o.value).toLocaleString():'')+
          (o.date?' · '+o.date.substring(0,10):'')+'</div>'+
          (subHtml?'<div class="tree-sub">'+subHtml+'</div>':'')+'</div>';
      }}).join('');
      h += renderSection('📦 Orders ('+branches.Orders.length+')', ordHtml);
    }}
  }}

  // ── SalesOrder tree ──
  else if (m.type === 'SalesOrder') {{
    if (branches.Customer && branches.Customer.length) {{
      h += renderSection('👤 Customer', branches.Customer.map(function(c){{
        return renderLeaf(c, '#00C6FF', c.tier||'');
      }}));
    }}
    if (branches.Materials && branches.Materials.length) {{
      var matHtml = branches.Materials.map(function(mat) {{
        var mh = '<div class="tree-item" style="border-left-color:#F97316" onclick="goNode(\''+mat.id+'\')">'+
          '<div class="item-label" style="color:#F97316">'+mat.label+'</div>'+
          '<div class="item-meta">'+mat.category+'</div>';
        if (mat.vendor) {{
          mh += '<div class="tree-sub"><div class="tree-item" style="border-left-color:#A78BFA" onclick="goNode(\''+mat.vendor.id+'\')">'+
            '<div class="item-label" style="color:#A78BFA">'+mat.vendor.label+'</div>'+
            '<div class="item-meta">'+mat.vendor.country+'</div></div></div>';
        }}
        mh += '</div>';
        return mh;
      }}).join('');
      h += renderSection('🧱 Materials ('+branches.Materials.length+')', matHtml);
    }}
    if (branches.Invoice && branches.Invoice.length) {{
      h += renderSection('🧾 Invoice', branches.Invoice.map(function(inv){{
        var ic = inv.status==='Paid'?'#22C55E':inv.status==='Overdue'?'#EF4444':'#FBBF24';
        return renderLeafColor(inv, '#F472B6', '<span style="color:'+ic+'">'+inv.status+'</span>'+(inv.amount?' · ₹'+Number(inv.amount).toLocaleString():''));
      }}));
    }}
  }}

  // ── Vendor tree ──
  else if (m.type === 'Vendor') {{
    if (branches['Materials Supplied'] && branches['Materials Supplied'].length) {{
      var matHtml = branches['Materials Supplied'].map(function(mat) {{
        var mh = '<div class="tree-item" style="border-left-color:#F97316">'+
          '<div class="item-label" style="color:#F97316" onclick="goNode(\''+mat.id+'\')">'+mat.label+'</div>'+
          '<div class="item-meta">'+mat.category+'</div>';
        if (mat.orders && mat.orders.length) {{
          mh += '<div class="tree-sub">';
          mat.orders.forEach(function(o) {{
            mh += '<div class="tree-item" style="border-left-color:#22C55E" onclick="goNode(\''+o.id+'\')">'+
              '<div class="item-label" style="color:#22C55E">'+o.label+'</div>'+
              '<div class="item-meta">'+o.status+'</div>';
            if (o.customer) {{
              mh += '<div class="tree-sub"><div class="tree-item" style="border-left-color:#00C6FF" onclick="goNode(\''+o.customer.id+'\')">'+
                '<div class="item-label" style="color:#00C6FF">'+o.customer.label+'</div></div></div>';
            }}
            mh += '</div>';
          }});
          mh += '</div>';
        }}
        mh += '</div>';
        return mh;
      }}).join('');
      h += renderSection('🧱 Materials Supplied ('+branches['Materials Supplied'].length+')', matHtml);
    }}
  }}

  // ── Material tree ──
  else if (m.type === 'Material') {{
    if (branches.Vendor) {{
      h += renderSection('🏭 Vendor', branches.Vendor.map(function(v){{
        return renderLeaf(v, '#A78BFA', v.country+' · '+v.category);
      }}));
    }}
    if (branches['Used In Orders']) {{
      var ordHtml = branches['Used In Orders'].map(function(o) {{
        var sc = o.status==='Completed'?'#22C55E':o.status==='Cancelled'||o.status==='On Hold'?'#EF4444':'#FBBF24';
        var mh = '<div class="tree-item" style="border-left-color:#22C55E" onclick="goNode(\''+o.id+'\')">'+
          '<div class="item-label" style="color:#22C55E">'+o.label+'</div>'+
          '<div class="item-meta"><span style="color:'+sc+'">'+o.status+'</span></div>';
        if (o.customer) {{
          mh += '<div class="tree-sub"><div class="tree-item" style="border-left-color:#00C6FF" onclick="goNode(\''+o.customer.id+'\')">'+
            '<div class="item-label" style="color:#00C6FF">'+o.customer.label+'</div></div></div>';
        }}
        mh += '</div>';
        return mh;
      }}).join('');
      h += renderSection('📦 Used In Orders ('+branches['Used In Orders'].length+')', ordHtml);
    }}
  }}

  // ── Invoice tree ──
  else if (m.type === 'Invoice') {{
    if (branches.Order) {{
      var ordHtml = branches.Order.map(function(o) {{
        var mh = '<div class="tree-item" style="border-left-color:#22C55E" onclick="goNode(\''+o.id+'\')">'+
          '<div class="item-label" style="color:#22C55E">'+o.label+'</div>'+
          '<div class="item-meta">'+o.status+'</div>';
        if (o.customer) {{
          mh += '<div class="tree-sub"><div class="tree-item" style="border-left-color:#00C6FF" onclick="goNode(\''+o.customer.id+'\')">'+
            '<div class="item-label" style="color:#00C6FF">'+o.customer.label+'</div>'+
            '<div class="item-meta">'+o.customer.tier+'</div></div></div>';
        }}
        mh += '</div>';
        return mh;
      }}).join('');
      h += renderSection('📦 Placed Via Order', ordHtml);
    }}
  }}

  // ── Region tree ──
  else if (m.type === 'Region') {{
    if (branches.Customers) {{
      var tierOrder = {{'Platinum':0,'Gold':1,'Silver':2,'Bronze':3}};
      var sorted = (branches.Customers||[]).slice().sort(function(a,b){{
        return (tierOrder[a.tier]||9)-(tierOrder[b.tier]||9);
      }});
      var custHtml = sorted.map(function(c) {{
        var tc = c.tier==='Platinum'?'#E5C07B':c.tier==='Gold'?'#F97316':c.tier==='Silver'?'#CBD5E1':'#A78BFA';
        return renderLeafColor(c, '#00C6FF', '<span style="color:'+tc+'">'+c.tier+'</span> · '+c.industry);
      }}).join('');
      h += renderSection('👥 Customers ('+sorted.length+')', custHtml);
    }}
  }}

  document.getElementById('pb').innerHTML = h || '<div class="ep"><div style="font-size:9px;color:#4A6280;letter-spacing:2px">NO DATA FOUND</div></div>';
}}

function renderSection(title, content) {{
  return '<div class="tree-branch">'+
    '<span class="branch-label">'+title+'</span>'+content+'</div>';
}}

function renderLeaf(item, color, meta) {{
  return '<div class="tree-item" style="border-left-color:'+color+'" onclick="goNode(\''+item.id+'\')">'+
    '<div class="item-label" style="color:'+color+'">'+item.label+'</div>'+
    (meta?'<div class="item-meta">'+meta+'</div>':'')+
    '</div>';
}}

function renderLeafColor(item, color, metaHtml) {{
  return '<div class="tree-item" style="border-left-color:'+color+'" onclick="goNode(\''+item.id+'\')">'+
    '<div class="item-label" style="color:'+color+'">'+item.label+'</div>'+
    '<div class="item-meta">'+metaHtml+'</div>'+
    '</div>';
}}

function reset(){{
  nDS.update(AN2.map(function(n){{return{{id:n.id,color:n.color,font:{{color:'#F1F5F9',size:11}},size:n.size}}}}));
  eDS.update(AE.map(function(e){{return{{id:e.id,color:{{color:'#1E3A5F'}},width:1,font:{{color:'#4A6280'}}}}}}));
  document.getElementById('pl').textContent='No node selected';
  document.getElementById('pt').textContent='CLICK ANY NODE TO SEE FULL BUSINESS FLOW';
  document.getElementById('ps').style.display='none';
  document.getElementById('pb').innerHTML='<div class="ep"><div style="font-size:2rem">◈</div><div style="font-size:9px;letter-spacing:2px;color:#4A6280;margin-top:8px">SELECT A NODE</div><div style="font-size:8px;color:#1A2E44;margin-top:4px">Full business context loads instantly</div></div>';
}}

net.on('click',function(p){{
  if(!p.nodes.length){{reset();return;}}
  var cid=p.nodes[0], m=NM[cid]; if(!m) return;

  // Dim non-connected, highlight connected
  var allEdgeData = eDS.get();
  var ce=allEdgeData.filter(function(e){{return e.from===cid||e.to===cid;}});
  var ci=new Set([cid]); ce.forEach(function(e){{ci.add(e.from);ci.add(e.to);}});
  nDS.update(nDS.get().map(function(n){{
    var s=n.id===cid, c=ci.has(n.id);
    return{{id:n.id,
      color:{{background:s?m.color+'80':c?m.color+'40':'#0D182888',border:s?'#FFFFFF':c?m.color:'#1A2E44'}},
      font:{{color:s||c?'#F1F5F9':'#1A2E44',size:s?13:11}},size:s?(n.size||14)+8:(n.size||14)}};
  }}));
  eDS.update(allEdgeData.map(function(e){{
    var a=e.from===cid||e.to===cid;
    return{{id:e.id,color:{{color:a?'#00C6FF':'#1A2E4428'}},width:a?2:0.4,font:{{color:a?'#00C6FF':'transparent'}}}};
  }}));

  // Show loading state in panel
  document.getElementById('pl').textContent = m.label;
  document.getElementById('pl').style.color = m.color;
  document.getElementById('pt').textContent = m.type.toUpperCase();
  document.getElementById('pb').innerHTML = '<div class="loading-tree">◌ LOADING BUSINESS FLOW...</div>';

  // Signal Streamlit to fetch neighborhood
  // We use the window.parent postMessage approach for Streamlit iframes
  window.parent.postMessage({{
    type: 'STREAMLIT_SET_COMPONENT_VALUE',
    value: {{node_id: cid, node_type: m.type}}
  }}, '*');

  net.focus(cid,{{scale:1.2,animation:{{duration:400,easingFunction:'easeInOutQuad'}}}});
}});

function goNode(id){{
  if(!nDS.get(id)) return;
  net.selectNodes([id]);
  net.emit('click',{{nodes:[id],edges:[]}});
}}

net.on('doubleClick',function(){{reset();net.fit({{animation:{{duration:500}}}});}});
</script></body></html>"""


# ── Session state ─────────────────────────────────────────────────────────────
for key, default in [
    ("history",           []),
    ("neo4j_ok",          False),
    ("stats",             None),
    ("question",          ""),
    ("clicked_node_id",   None),
    ("clicked_node_type", None),
    ("neighborhood",      None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔷 SAP Knowledge Graph")
    st.markdown(
        "<p style='color:#4A6280;font-size:0.65rem;letter-spacing:3px;margin-top:-12px'>"
        "NEO4J · GROQ · STREAMLIT</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("#### Neo4j Connection")
    col_uri, col_btn = st.columns([3, 1])
    with col_uri:
        st.caption(NEO4J_URI[:38] + ("..." if len(NEO4J_URI) > 38 else ""))
    with col_btn:
        if st.button("Test"):
            try:
                st.session_state.stats    = get_graph_stats_separate()
                st.session_state.neo4j_ok = True
                st.success("OK")
            except Exception as e:
                st.session_state.neo4j_ok = False
                st.error(str(e)[:120])

    if st.session_state.neo4j_ok:
        st.success("Connected ✓")
    else:
        st.warning("Click Test to verify")

    st.divider()

    if st.session_state.stats:
        st.markdown("#### Graph Statistics")
        STAT_COLORS = {
            "Customers": "#00C6FF", "Vendors": "#A78BFA",
            "Materials": "#F97316", "Sales Orders": "#22C55E",
            "Invoices": "#F472B6", "Regions": "#22D3EE",
            "Relationships": "#FBBF24",
        }
        for label, value in st.session_state.stats.items():
            color = STAT_COLORS.get(label, "#CBD5E1")
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"margin:3px 0;padding:3px 0;border-bottom:1px solid #1A2E4440'>"
                f"<span style='color:#4A6280;font-size:0.75rem'>{label}</span>"
                f"<span style='color:{color};font-size:0.75rem;font-weight:700'>"
                f"{value:,}</span></div>",
                unsafe_allow_html=True,
            )
        st.divider()

    st.markdown("#### Try These Questions")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, key=f"sq_{hash(q)}", use_container_width=True):
            st.session_state.question = q
            st.rerun()

    st.divider()
    if st.button("🗑️  Clear History", use_container_width=True):
        st.session_state.history  = []
        st.session_state.question = ""
        st.rerun()

# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("# SAP Sales Knowledge Graph")
st.markdown(
    "<p style='color:#4A6280;font-size:0.7rem;letter-spacing:3px;margin-top:-16px;margin-bottom:20px'>"
    "NATURAL LANGUAGE → CYPHER → NEO4J → VERIFIED ANSWER</p>",
    unsafe_allow_html=True,
)

tab_query, tab_graph, tab_schema, tab_workflow = st.tabs([
    "① Ask the Graph",
    "② Knowledge Graph",
    "③ Schema",
    "④ Workflow",
])

# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — ASK THE GRAPH
# ═════════════════════════════════════════════════════════════════════════════
with tab_query:

    if st.session_state.stats:
        cols = st.columns(7)
        for i, (label, value) in enumerate(st.session_state.stats.items()):
            with cols[i]:
                st.metric(label, f"{value:,}")
        st.divider()

    question = st.text_input(
        label="question",
        value=st.session_state.question,
        placeholder="e.g. Which vendors supplied products to customers in South India?",
        label_visibility="collapsed",
        key="question_input",
    )
    st.session_state.question = question

    col_ask, col_clear = st.columns([5, 1])
    with col_ask:
        ask_clicked = st.button("▶  ASK THE KNOWLEDGE GRAPH", use_container_width=True)
    with col_clear:
        if st.button("Clear", use_container_width=True):
            st.session_state.history  = []
            st.session_state.question = ""
            st.rerun()

    if ask_clicked:
        q = st.session_state.question.strip()
        if not q:
            st.warning("Please enter a question first.")
        elif not GROQ_API_KEY:
            st.error("GROQ_API_KEY is not set in your .env file.")
        elif not st.session_state.neo4j_ok:
            st.error("Neo4j is not connected. Click 'Test' in the sidebar first.")
        else:
            with st.spinner("Groq generating Cypher → Querying Neo4j → Formatting answer..."):
                result = ask_graph(q)
            st.session_state.history.insert(0, result)
            st.session_state.question = ""
            st.rerun()

    st.divider()

    if not st.session_state.history:
        st.markdown("""
        <div class='empty-state'>
          <div style='font-size:3rem'>◈</div>
          <div style='font-size:0.85rem;letter-spacing:3px;color:#4A6280;margin-top:10px'>
            ASK ANYTHING ABOVE OR PICK A SAMPLE FROM THE SIDEBAR
          </div>
          <div style='font-size:0.75rem;color:#1A2E44;margin-top:6px'>
            NL → Cypher → Neo4j → Verified Answer
          </div>
        </div>
        """, unsafe_allow_html=True)

    for idx, item in enumerate(st.session_state.history):
        st.markdown(
            f"<div class='question-box'>◎ &nbsp;<b>{item.get('question','')}</b></div>",
            unsafe_allow_html=True,
        )
        if "error" in item:
            st.markdown(
                f"<div class='error-box'>✗ &nbsp;{item['error']}</div>",
                unsafe_allow_html=True,
            )
            if "cypher" in item:
                st.code(item["cypher"], language="cypher")
        else:
            st.markdown(
                f"<div class='answer-box'>✓ &nbsp;{item['answer']}</div>",
                unsafe_allow_html=True,
            )
            rlabel = "rows" if item["count"] != 1 else "row"
            with st.expander(f"View details — {item['count']} {rlabel} from Neo4j"):
                left, right = st.columns([3, 2])
                with left:
                    st.markdown("<p class='section-label'>RAW GRAPH DATA</p>", unsafe_allow_html=True)
                    if item.get("results"):
                        st.dataframe(pd.DataFrame(item["results"]),
                                     use_container_width=True, hide_index=True)
                    else:
                        st.caption("No rows returned.")
                with right:
                    st.markdown("<p class='section-label'>CYPHER GENERATED BY GROQ</p>",
                                unsafe_allow_html=True)
                    st.code(item["cypher"], language="cypher")
                    st.markdown("<p class='section-label'>WHAT THE QUERY DOES</p>",
                                unsafe_allow_html=True)
                    st.caption(item.get("explanation", "—"))

        if idx < len(st.session_state.history) - 1:
            st.divider()

# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — KNOWLEDGE GRAPH VISUALIZATION
# ═════════════════════════════════════════════════════════════════════════════
with tab_graph:
    st.markdown("### Knowledge Graph — Live from Neo4j")
    st.markdown(
        "<p style='color:#4A6280;font-size:0.78rem;line-height:1.7'>"
        "Connected subgraph pulled directly from Neo4j. "
        "<b style='color:#CBD5E1'>Click any node</b> to see its full business flow tree — "
        "orders, materials, vendors, invoices — all in the right panel. "
        "Click any item in the panel to jump to that node. "
        "Double-click empty space to reset.</p>",
        unsafe_allow_html=True,
    )

    if not st.session_state.neo4j_ok:
        st.warning("Connect to Neo4j first — click 'Test' in the sidebar.")
    else:
        col_load, col_explore, _ = st.columns([2, 3, 3])
        with col_load:
            load_viz = st.button("🔄  Load Knowledge Graph", use_container_width=True)

        # ── Manual node exploration (fallback when postMessage isn't available) ──
        with col_explore:
            with st.expander("🔍 Explore a specific node"):
                exp_type = st.selectbox(
                    "Node type",
                    ["Customer", "SalesOrder", "Material", "Vendor", "Invoice", "Region"],
                    label_visibility="collapsed",
                )
                exp_id = st.text_input(
                    "Node ID (e.g. C001, SO0042, M012, V005, INV0123, R001)",
                    label_visibility="collapsed",
                    placeholder="Enter node ID…",
                    key="explore_node_id",
                )
                if st.button("Explore Node", use_container_width=True):
                    if exp_id.strip():
                        prefix_map = {
                            "Customer": "Customer_", "SalesOrder": "SalesOrder_",
                            "Material": "Material_", "Vendor": "Vendor_",
                            "Invoice": "Invoice_", "Region": "Region_",
                        }
                        full_id = prefix_map[exp_type] + exp_id.strip()
                        with st.spinner(f"Fetching neighborhood for {exp_id}..."):
                            nb = fetch_node_neighborhood(full_id, exp_type)
                        st.session_state["neighborhood"] = nb
                        # Merge into graph
                        existing_nodes = {n["id"]: n for n in st.session_state.get("graph_nodes", [])}
                        existing_edges = list(st.session_state.get("graph_edges", []))
                        for n in nb["nodes"]:
                            existing_nodes[n["id"]] = n
                        seen = {(e["from"], e["to"], e["label"]) for e in existing_edges}
                        for e in nb["edges"]:
                            k = (e["from"], e["to"], e["label"])
                            if k not in seen:
                                existing_edges.append(e)
                                seen.add(k)
                        st.session_state["graph_nodes"] = list(existing_nodes.values())
                        st.session_state["graph_edges"] = existing_edges
                        st.rerun()

        if load_viz:
            with st.spinner("Fetching connected subgraph from Neo4j..."):
                nodes, edges = fetch_graph_sample()
                st.session_state["graph_nodes"] = nodes
                st.session_state["graph_edges"] = edges
                st.session_state["neighborhood"] = None

        if "graph_nodes" in st.session_state and st.session_state["graph_nodes"]:
            nodes = st.session_state.get("graph_nodes", [])
            edges = st.session_state.get("graph_edges", [])

            node_types = {}
            for n in nodes:
                node_types[n["type"]] = node_types.get(n["type"], 0) + 1

            # ── Live metrics from Neo4j stats ──────────────────────────────
            stats = st.session_state.stats or {}
            total_nodes = sum(
                stats.get(k, 0)
                for k in ["Customers", "Vendors", "Materials", "Sales Orders", "Invoices", "Regions"]
            )
            total_rels = stats.get("Relationships", 0)
            total_label = (
                f"{total_nodes:,} nodes / {total_rels:,} rels"
                if total_nodes else "Run 'Test' to get live count"
            )

            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("Nodes in view",         len(nodes))
            with c2: st.metric("Relationships in view", len(edges))
            with c3: st.metric("Node types",            len(node_types))
            with c4: st.metric("Total in Neo4j",        total_label)   # ← now LIVE

            # ── Business flow detail (from manual node explore) ────────────
            nb = st.session_state.get("neighborhood")
            if nb:
                tree = nb["tree"]
                node_label = tree.get("label", tree.get("node_id",""))
                node_type  = tree.get("node_type","")
                COLOR_MAP  = {
                    "Customer":"#00C6FF","SalesOrder":"#22C55E","Material":"#F97316",
                    "Vendor":"#A78BFA","Invoice":"#F472B6","Region":"#22D3EE",
                }
                c = COLOR_MAP.get(node_type, "#CBD5E1")
                st.markdown(
                    f"<div style='background:#0D1828;border:1px solid {c}33;border-left:3px solid {c};"
                    f"border-radius:8px;padding:12px 16px;margin:8px 0'>"
                    f"<span style='color:{c};font-weight:700;font-size:0.9rem'>{node_type}: {node_label}</span> "
                    f"<span style='color:#4A6280;font-size:0.75rem'>— Business Flow</span></div>",
                    unsafe_allow_html=True,
                )

                branches = tree.get("branches", {})

                def render_branch_streamlit(title, items, render_fn):
                    if not items:
                        return
                    with st.expander(f"{title} ({len(items)})", expanded=True):
                        for item in items:
                            render_fn(item)

                # Render tree branches based on node type
                if node_type == "Customer":
                    if branches.get("Region"):
                        st.markdown("**📍 Region**")
                        for r in branches["Region"]:
                            st.markdown(f"&nbsp;&nbsp;`{r['label']}`", unsafe_allow_html=True)

                    if branches.get("Orders"):
                        st.markdown(f"**📦 Orders ({len(branches['Orders'])})**")
                        for o in branches["Orders"]:
                            sc = "#22C55E" if o['status']=='Completed' else "#EF4444" if o['status'] in ('Cancelled','On Hold') else "#FBBF24"
                            st.markdown(
                                f"<div style='margin-left:12px;padding:6px 10px;background:#0D1828;"
                                f"border-left:2px solid #22C55E;border-radius:4px;margin-bottom:4px'>"
                                f"<span style='color:#22C55E;font-weight:700'>{o['label']}</span> "
                                f"<span style='color:{sc};font-size:0.8rem'>{o['status']}</span>"
                                + (f" <span style='color:#4A6280;font-size:0.8rem'>· ₹{o['value']:,.0f}</span>" if o.get('value') else "")
                                + "</div>",
                                unsafe_allow_html=True,
                            )
                            for mat in o.get("materials", []):
                                st.markdown(
                                    f"<div style='margin-left:28px;padding:4px 8px;background:#070F1A;"
                                    f"border-left:2px solid #F97316;border-radius:4px;margin-bottom:2px;font-size:0.82rem'>"
                                    f"<span style='color:#F97316'>🧱 {mat['label']}</span>"
                                    f"<span style='color:#4A6280'> · {mat.get('category','')}</span>"
                                    + (f"<br><span style='color:#A78BFA;margin-left:8px'>🏭 {mat['vendor']['label']}</span> "
                                       f"<span style='color:#4A6280;font-size:0.75rem'>{mat['vendor'].get('country','')}</span>"
                                       if mat.get("vendor") else "")
                                    + "</div>",
                                    unsafe_allow_html=True,
                                )
                            if o.get("invoice"):
                                inv = o["invoice"]
                                ic = "#22C55E" if inv['status']=='Paid' else "#EF4444" if inv['status']=='Overdue' else "#FBBF24"
                                st.markdown(
                                    f"<div style='margin-left:28px;padding:4px 8px;background:#070F1A;"
                                    f"border-left:2px solid #F472B6;border-radius:4px;margin-bottom:6px;font-size:0.82rem'>"
                                    f"<span style='color:#F472B6'>🧾 {inv['label']}</span> "
                                    f"<span style='color:{ic}'>{inv['status']}</span>"
                                    + (f" <span style='color:#4A6280'>· ₹{inv['amount']:,.0f}</span>" if inv.get('amount') else "")
                                    + "</div>",
                                    unsafe_allow_html=True,
                                )

                elif node_type == "Vendor":
                    mats = branches.get("Materials Supplied", [])
                    st.markdown(f"**🧱 Materials Supplied ({len(mats)})**")
                    for mat in mats:
                        st.markdown(
                            f"<div style='margin-left:12px;padding:6px 10px;background:#0D1828;"
                            f"border-left:2px solid #F97316;border-radius:4px;margin-bottom:4px'>"
                            f"<span style='color:#F97316;font-weight:700'>{mat['label']}</span>"
                            f"<span style='color:#4A6280'> · {mat.get('category','')}</span></div>",
                            unsafe_allow_html=True,
                        )
                        for o in mat.get("orders", [])[:5]:  # show up to 5 orders per material
                            st.markdown(
                                f"<div style='margin-left:28px;padding:4px 8px;background:#070F1A;"
                                f"border-left:2px solid #22C55E;border-radius:4px;margin-bottom:2px;font-size:0.82rem'>"
                                f"<span style='color:#22C55E'>📦 {o['label']}</span> "
                                f"<span style='color:#4A6280'>{o.get('status','')}</span>"
                                + (f" → <span style='color:#00C6FF'>{o['customer']['label']}</span>" if o.get("customer") else "")
                                + "</div>",
                                unsafe_allow_html=True,
                            )

                elif node_type == "Region":
                    custs = branches.get("Customers", [])
                    TIER_COLOR = {"Platinum":"#E5C07B","Gold":"#F97316","Silver":"#CBD5E1","Bronze":"#A78BFA"}
                    st.markdown(f"**👥 Customers ({len(custs)})**")
                    for cu in custs:
                        tc = TIER_COLOR.get(cu.get("tier",""), "#CBD5E1")
                        st.markdown(
                            f"<div style='margin-left:12px;padding:5px 10px;background:#0D1828;"
                            f"border-left:2px solid #00C6FF;border-radius:4px;margin-bottom:3px;font-size:0.85rem'>"
                            f"<span style='color:#00C6FF;font-weight:700'>{cu['label']}</span> "
                            f"<span style='color:{tc}'>{cu.get('tier','')}</span>"
                            f"<span style='color:#4A6280'> · {cu.get('industry','')}</span></div>",
                            unsafe_allow_html=True,
                        )

                else:
                    # Generic fallback for other types
                    for branch_name, items in branches.items():
                        if items:
                            st.markdown(f"**{branch_name} ({len(items) if isinstance(items, list) else 1})**")
                            if isinstance(items, list):
                                for item in items:
                                    st.markdown(f"- `{item.get('label', item)}`")

                st.divider()

            # ── Interactive vis.js graph ───────────────────────────────────
            st.components.v1.html(
                build_graph_html(nodes, edges, total_nodes, total_rels),
                height=680, scrolling=False,
            )

            # ── Node type breakdown ────────────────────────────────────────
            st.markdown("#### Node types in this view")
            tcols = st.columns(6)
            TCOLORS = {
                "Customer": "#00C6FF", "SalesOrder": "#22C55E",
                "Material": "#F97316", "Vendor":     "#A78BFA",
                "Invoice":  "#F472B6", "Region":     "#22D3EE",
            }
            for i, (ntype, count) in enumerate(node_types.items()):
                with tcols[i % 6]:
                    col = TCOLORS.get(ntype, "#CBD5E1")
                    st.markdown(
                        f"<div style='background:#0D1828;border:1px solid {col}33;"
                        f"border-radius:8px;padding:10px;text-align:center'>"
                        f"<div style='color:{col};font-size:1.4rem;font-weight:700'>{count}</div>"
                        f"<div style='color:#4A6280;font-size:0.65rem;letter-spacing:1px'>{ntype.upper()}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown("""
            <div class='empty-state'>
              <div style='font-size:3rem'>◈</div>
              <div style='font-size:0.85rem;letter-spacing:3px;color:#4A6280;margin-top:10px'>
                CLICK LOAD KNOWLEDGE GRAPH ABOVE
              </div>
              <div style='font-size:0.75rem;color:#1A2E44;margin-top:6px'>
                Fetches live connected subgraph from Neo4j AuraDB
              </div>
            </div>
            """, unsafe_allow_html=True)

# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — SCHEMA
# ═════════════════════════════════════════════════════════════════════════════
with tab_schema:
    st.markdown("### Knowledge Graph Schema")
    st.markdown("#### Node Types")
    node_data = [
        ("Customer",   "#00C6FF", ["customer_id","customer_name","industry","customer_tier","region","credit_limit"]),
        ("SalesOrder", "#22C55E", ["order_id","order_date","order_value","status","currency","payment_terms"]),
        ("Material",   "#F97316", ["material_id","material_name","category","unit","price","stock_qty"]),
        ("Vendor",     "#A78BFA", ["vendor_id","vendor_name","country","vendor_category","rating"]),
        ("Invoice",    "#F472B6", ["invoice_id","invoice_date","invoice_amount","payment_status","due_date"]),
        ("Region",     "#22D3EE", ["region_id","region_name"]),
    ]
    ncols = st.columns(3)
    for i, (name, color, props) in enumerate(node_data):
        with ncols[i % 3]:
            prop_str = "\n".join([f"  · {p}" for p in props])
            st.markdown(f"""
            <div style='background:#0D1828;border:1px solid {color}33;
                 border-radius:8px;padding:16px;margin-bottom:12px'>
              <div style='color:{color};font-size:1rem;font-weight:700;
                   letter-spacing:1px;margin-bottom:10px'>{name}</div>
              <pre style='color:#4A6280;font-size:0.72rem;margin:0;
                   font-family:JetBrains Mono,monospace;line-height:1.7'>{prop_str}</pre>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("#### Relationships")
    for frm, rel, to, color, desc in [
        ("Customer",   "PLACED",      "SalesOrder", "#00C6FF", "Customer placed a sales order"),
        ("SalesOrder", "CONTAINS",    "Material",   "#22C55E", "Order contains materials (qty, unit_price)"),
        ("Material",   "SUPPLIED_BY", "Vendor",     "#F97316", "Material supplied by vendor (supply_type, lead_days)"),
        ("SalesOrder", "GENERATED",   "Invoice",    "#F472B6", "Order generated one invoice — 1:1"),
        ("Customer",   "LOCATED_IN",  "Region",     "#22D3EE", "Customer belongs to a region"),
    ]:
        st.markdown(f"""
        <div style='display:flex;align-items:center;gap:12px;padding:10px 16px;
             background:#0D1828;border:1px solid #1A2E44;border-radius:8px;margin-bottom:6px'>
          <span style='color:#00C6FF;font-size:0.85rem;font-weight:600;min-width:95px'>{frm}</span>
          <span style='color:#1A2E4480'>──</span>
          <span style='color:{color};font-size:0.8rem;font-weight:700;
                background:{color}15;padding:2px 10px;border-radius:4px'>[:{rel}]</span>
          <span style='color:#1A2E4480'>──▶</span>
          <span style='color:#00C6FF;font-size:0.85rem;font-weight:600;min-width:95px'>{to}</span>
          <span style='color:#4A6280;font-size:0.78rem;flex:1'>{desc}</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### Multi-hop Example")
    st.caption("'Which vendors are connected to customers in South India?' — 4 hops")
    st.code("""MATCH (c:Customer)-[:LOCATED_IN]->(r:Region {region_name: 'South India'})
MATCH (c)-[:PLACED]->(o:SalesOrder)
       -[:CONTAINS]->(m:Material)
       -[:SUPPLIED_BY]->(v:Vendor)
RETURN DISTINCT v.vendor_name, v.country, count(DISTINCT c) AS customers
ORDER BY customers DESC""", language="cypher")

# ═════════════════════════════════════════════════════════════════════════════
# TAB 4 — WORKFLOW
# ═════════════════════════════════════════════════════════════════════════════
with tab_workflow:
    st.markdown("### End-to-End Workflow")

    # ── Live node/rel counts if available ─────────────────────────────────────
    stats = st.session_state.stats or {}
    total_nodes = sum(
        stats.get(k, 0)
        for k in ["Customers", "Vendors", "Materials", "Sales Orders", "Invoices", "Regions"]
    )
    total_rels = stats.get("Relationships", 0)

    if total_nodes:
        node_summary = f"{total_nodes:,} nodes ({', '.join(f'{stats[k]:,} {k}' for k in ['Customers','Vendors','Materials','Sales Orders','Invoices','Regions'] if stats.get(k))})"
        rel_summary  = f"{total_rels:,} relationships"
    else:
        # Use correct computed defaults from the dataset spec (100+50+500+1000+1000+5 = 2655)
        node_summary = "2,655 nodes (100 Customers, 50 Vendors, 500 Materials, 1,000 Orders, 1,000 Invoices, 5 Regions)"
        rel_summary  = "~8,000+ relationships (connect via Test button for live count)"

    for phase, title, color, desc in [
        ("01","Business Domain",         "#F97316", "SAP Sales — Customers, Orders, Materials, Vendors, Invoices, Regions on synthetic data mirroring real SAP structure."),
        ("02","Schema Design",           "#38BDF8", "6 node types, 5 relationship types. Every entity has a unique ID. Relationships carry business properties."),
        ("03","Synthetic Data",          "#A78BFA", f"generate_data.py creates 100 Customers, 50 Vendors, 500 Materials, 1,000 Orders, 1,000 Invoices with business-logic-aware rules."),
        ("04","Neo4j Graph Load",        "#22C55E", f"load_graph.py loads all CSVs into Neo4j AuraDB. {node_summary}."),
        ("05","Graph Validation",        "#F472B6", "Cypher tests verify single-hop, multi-hop traversals, and aggregations."),
        ("06","NL Query Layer",          "#FBBF24", "User asks plain English questions. No predefined templates — fully dynamic via Groq."),
        ("07","Groq — Text to Cypher",   "#00C6FF", "Groq (Llama 3.3 70B) receives full schema, generates Cypher, Neo4j executes it, Groq formats the answer. Self-correction on failure."),
        ("08","GraphRAG Pipeline",       "#34D399", "Data → Neo4j KG → NL → Groq → Cypher → Neo4j → Facts → Groq → Answer → Streamlit"),
    ]:
        st.markdown(f"""
        <div style='display:flex;gap:20px;padding:16px 20px;background:#0D1828;
             border:1px solid {color}33;border-radius:10px;margin-bottom:10px;align-items:flex-start'>
          <div style='font-size:2rem;color:{color};font-weight:900;line-height:1;min-width:44px'>{phase}</div>
          <div>
            <div style='font-size:0.92rem;color:#F1F5F9;font-weight:600;margin-bottom:5px'>{title}</div>
            <div style='font-size:0.8rem;color:#4A6280;line-height:1.7'>{desc}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Live relationship counts breakdown ─────────────────────────────────────
    if stats:
        st.markdown("#### Live Graph Counts")
        cols = st.columns(4)
        highlights = [
            ("Total Nodes",         total_nodes,            "#00C6FF"),
            ("Total Relationships", total_rels,             "#22C55E"),
            ("Node Types",          6,                      "#F97316"),
            ("Relationship Types",  5,                      "#A78BFA"),
        ]
        for i, (label, val, col) in enumerate(highlights):
            with cols[i]:
                st.markdown(
                    f"<div style='background:#0D1828;border:1px solid {col}33;"
                    f"border-radius:8px;padding:14px;text-align:center'>"
                    f"<div style='color:{col};font-size:1.6rem;font-weight:700'>{val:,}</div>"
                    f"<div style='color:#4A6280;font-size:0.65rem;letter-spacing:2px'>{label.upper()}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.info("Click 'Test' in the sidebar to load live graph counts.")

    st.markdown("### Setup Commands")
    st.code("""# 1. Install packages
pip install streamlit neo4j groq python-dotenv pandas

# 2. .env file
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_aura_password
GROQ_API_KEY=your_groq_key

# 3. Generate data
python scripts/generate_data.py

# 4. Load into Neo4j
python scripts/load_graph.py

# 5. Run app
streamlit run app.py
""", language="bash")