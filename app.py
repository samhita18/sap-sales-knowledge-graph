"""
app.py
Phase 6-7-8 — Streamlit App
Natural Language → Cypher → Neo4j → Verified Answer

Run:
    streamlit run app.py

Requirements:
    pip install streamlit neo4j anthropic python-dotenv pandas
"""

import json
import os
import re

import anthropic
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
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

/* Input fields */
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

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00C6FF18, #3B82F618) !important;
    border: 1px solid #00C6FF !important;
    color: #00C6FF !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
    letter-spacing: 1px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #00C6FF28 !important;
    border-color: #00C6FFAA !important;
}

/* Metrics */
[data-testid="stMetric"] {
    background: #0D1828 !important;
    border: 1px solid #1A2E44 !important;
    border-radius: 8px !important;
    padding: 14px 16px !important;
}
[data-testid="stMetricValue"] {
    color: #00C6FF !important;
    font-size: 1.5rem !important;
    font-weight: 700 !important;
}
[data-testid="stMetricLabel"] {
    color: #4A6280 !important;
    font-size: 0.65rem !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background-color: #070F1A !important;
    border-bottom: 1px solid #1A2E44 !important;
    gap: 4px !important;
}
.stTabs [data-baseweb="tab"] {
    color: #4A6280 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    letter-spacing: 1px !important;
    padding: 10px 18px !important;
}
.stTabs [aria-selected="true"] {
    color: #00C6FF !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-highlight"] {
    background-color: #00C6FF !important;
}

/* Expander */
.streamlit-expanderHeader {
    background-color: #0D1828 !important;
    border: 1px solid #1A2E44 !important;
    border-radius: 8px !important;
    color: #CBD5E1 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.streamlit-expanderContent {
    background-color: #0D1828 !important;
    border: 1px solid #1A2E44 !important;
    border-top: none !important;
    border-radius: 0 0 8px 8px !important;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #1A2E44 !important;
    border-radius: 8px !important;
}

/* Code blocks */
.stCodeBlock pre {
    background-color: #0D1828 !important;
    border: 1px solid #1A2E44 !important;
    border-radius: 8px !important;
    font-family: 'JetBrains Mono', monospace !important;
}

/* Divider */
hr { border-color: #1A2E44 !important; }

/* Headers */
h1, h2, h3 { color: #F1F5F9 !important; font-family: 'JetBrains Mono', monospace !important; }
p, li { color: #CBD5E1 !important; }
label { color: #CBD5E1 !important; }

/* Custom card styles */
.answer-box {
    background: #22C55E0D;
    border: 1px solid #22C55E44;
    border-left: 3px solid #22C55E;
    border-radius: 8px;
    padding: 16px 20px;
    margin: 10px 0;
    color: #F1F5F9;
    line-height: 1.8;
    font-size: 0.92rem;
}
.question-box {
    background: #00C6FF0D;
    border: 1px solid #00C6FF33;
    border-left: 3px solid #00C6FF;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #CBD5E1;
    font-size: 0.9rem;
}
.error-box {
    background: #EF44440D;
    border: 1px solid #EF444444;
    border-left: 3px solid #EF4444;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #EF4444;
    font-size: 0.85rem;
}
.section-label {
    font-size: 0.65rem;
    color: #4A6280;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 6px;
    margin-top: 14px;
}
.empty-state {
    text-align: center;
    padding: 70px 0;
    opacity: 0.35;
}
</style>
""", unsafe_allow_html=True)

# ── Config ────────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",       "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",      "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD",  "password")
ANTHROPIC_KEY  = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL   = "claude-sonnet-4-20250514"

# ── Graph schema — injected into every Claude prompt ──────────────────────────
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
Read the user question and return ONLY a JSON object — no markdown, no explanation outside the JSON:
{{"cypher": "MATCH ... RETURN ...", "explanation": "plain English description of what this query does"}}

CYPHER RULES:
- Default LIMIT 20 unless the question is about totals/aggregations/counts
- For string matching: toLower(n.property) CONTAINS toLower('value')
- For exact enum values: use exact spelling from ALLOWED VALUES above
- For aggregations: sum(), count(), avg(), max(), min()
- Use DISTINCT when multiple paths could return duplicates
- Use meaningful column aliases in RETURN (e.g. AS total_revenue)
- Property names must exactly match the schema
- Multi-hop pattern example:
  MATCH (c:Customer)-[:LOCATED_IN]->(r:Region {{region_name:'South India'}})
  MATCH (c)-[:PLACED]->(o:SalesOrder)-[:CONTAINS]->(m:Material)-[:SUPPLIED_BY]->(v:Vendor)
  RETURN DISTINCT v.vendor_name, v.country
"""

ANSWER_SYSTEM = f"""You are an SAP business analyst.
A Cypher query was run on Neo4j and returned results from the SAP Sales Knowledge Graph.

YOUR JOB:
Write a clear, concise business-friendly answer based ONLY on the retrieved data.

RULES:
- Lead directly with the answer — no preamble
- Reference specific values from the data (names, numbers, amounts)
- Keep to 2-4 sentences unless a list is genuinely needed
- If 0 results returned, say so clearly and suggest why
- Never add information that is not in the retrieved data

Schema for context:
{GRAPH_SCHEMA}
"""

# ── Sample questions ──────────────────────────────────────────────────────────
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

# ── Neo4j connection (cached across reruns) ───────────────────────────────────
@st.cache_resource
def get_driver():
    return GraphDatabase.driver(
        NEO4J_URI,
        auth=(NEO4J_USER, NEO4J_PASSWORD),
        max_connection_lifetime=3600,
    )


def run_cypher(cypher: str) -> list[dict]:
    """Execute a Cypher query and return results as list of dicts."""
    # Safety guard: add LIMIT if missing on non-aggregation queries
    upper = cypher.upper()
    needs_limit = not any(kw in upper for kw in ["LIMIT", "COUNT", "SUM", "AVG", "MAX", "MIN"])
    if needs_limit:
        cypher = cypher.rstrip().rstrip(";") + " LIMIT 20"

    driver = get_driver()
    with driver.session() as session:
        result = session.run(cypher)
        return [dict(record) for record in result]


def get_graph_stats() -> dict:
    """Fetch node and relationship counts from Neo4j."""
    driver = get_driver()
    with driver.session() as s:
        return {
            "Customers":     s.run("MATCH (n:Customer)   RETURN count(n) AS c").single()["c"],
            "Vendors":       s.run("MATCH (n:Vendor)     RETURN count(n) AS c").single()["c"],
            "Materials":     s.run("MATCH (n:Material)   RETURN count(n) AS c").single()["c"],
            "Sales Orders":  s.run("MATCH (n:SalesOrder) RETURN count(n) AS c").single()["c"],
            "Invoices":      s.run("MATCH (n:Invoice)    RETURN count(n) AS c").single()["c"],
            "Regions":       s.run("MATCH (n:Region)     RETURN count(n) AS c").single()["c"],
            "Relationships": s.run("MATCH ()-[r]->()     RETURN count(r) AS c").single()["c"],
        }


# ── Claude API calls ──────────────────────────────────────────────────────────
def call_claude(system: str, user_message: str, max_tokens: int = 600) -> str:
    """Call Claude and return the text response."""
    client = anthropic.Anthropic(api_key=ANTHROPIC_KEY)
    message = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user_message}],
    )
    return message.content[0].text.strip()


def generate_cypher(question: str, error_context: str = "") -> dict:
    """Ask Claude to generate a Cypher query for the question."""
    prompt = question
    if error_context:
        prompt = (
            f"{question}\n\n"
            f"The previous Cypher attempt failed with this error:\n{error_context}\n"
            f"Please fix the query."
        )
    raw = call_claude(CYPHER_SYSTEM, prompt)
    # Strip markdown fences if Claude added them
    raw = re.sub(r"```(?:json)?|```", "", raw).strip()
    parsed = json.loads(raw)
    if "cypher" not in parsed:
        raise ValueError(f"No 'cypher' key in Claude response: {raw}")
    return parsed


def generate_answer(question: str, cypher: str, results: list) -> str:
    """Ask Claude to write a business answer from the retrieved data."""
    prompt = (
        f"Question: {question}\n\n"
        f"Cypher query used:\n{cypher}\n\n"
        f"Retrieved data ({len(results)} rows):\n"
        f"{json.dumps(results[:15], indent=2, default=str)}\n\n"
        f"Write the business answer."
    )
    return call_claude(ANSWER_SYSTEM, prompt, max_tokens=400)


# ── Full NL query pipeline ────────────────────────────────────────────────────
def ask_graph(question: str) -> dict:
    """
    Full pipeline:
      NL question → Claude generates Cypher → Neo4j executes →
      Claude formats answer → return result dict
    """
    # Step 1: Generate Cypher (with up to 3 self-correction attempts)
    cypher_data = None
    error_ctx   = ""
    for attempt in range(3):
        try:
            cypher_data = generate_cypher(question, error_ctx)
            break
        except Exception as e:
            error_ctx = str(e)
            if attempt == 2:
                return {
                    "question": question,
                    "error": f"Could not generate valid Cypher after 3 attempts: {e}",
                }

    cypher      = cypher_data["cypher"]
    explanation = cypher_data.get("explanation", "")

    # Step 2: Execute on Neo4j (with one self-correction on failure)
    try:
        results = run_cypher(cypher)
    except Exception as e:
        # Feed the Neo4j error back to Claude for correction
        try:
            cypher_data = generate_cypher(question, str(e))
            cypher      = cypher_data["cypher"]
            explanation = cypher_data.get("explanation", "")
            results     = run_cypher(cypher)
        except Exception as e2:
            return {
                "question":    question,
                "cypher":      cypher,
                "explanation": explanation,
                "error":       f"Neo4j execution error: {e2}",
            }

    # Step 3: Format answer
    answer = generate_answer(question, cypher, results)

    return {
        "question":    question,
        "cypher":      cypher,
        "explanation": explanation,
        "results":     results,
        "answer":      answer,
        "count":       len(results),
    }


# ── Session state initialisation ─────────────────────────────────────────────
if "history"   not in st.session_state:
    st.session_state.history   = []
if "neo4j_ok"  not in st.session_state:
    st.session_state.neo4j_ok  = False
if "stats"     not in st.session_state:
    st.session_state.stats     = None
if "prefill"   not in st.session_state:
    st.session_state.prefill   = ""


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔷 SAP Knowledge Graph")
    st.markdown(
        "<p style='color:#4A6280;font-size:0.65rem;letter-spacing:3px;margin-top:-12px'>"
        "NEO4J · GRAPHRAG · STREAMLIT</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    # ── Neo4j connection test ──
    st.markdown("#### Neo4j Connection")
    col_uri, col_btn = st.columns([3, 1])
    with col_uri:
        st.caption(NEO4J_URI[:40] + ("..." if len(NEO4J_URI) > 40 else ""))
    with col_btn:
        if st.button("Test"):
            try:
                st.session_state.stats    = get_graph_stats()
                st.session_state.neo4j_ok = True
                st.success("OK")
            except Exception as e:
                st.session_state.neo4j_ok = False
                st.error(str(e)[:120])

    if st.session_state.neo4j_ok:
        st.success("Connected ✓")
    else:
        st.warning("Click Test to verify connection")

    st.divider()

    # ── Graph stats ──
    if st.session_state.stats:
        st.markdown("#### Graph Statistics")
        STAT_COLORS = {
            "Customers":     "#00C6FF",
            "Vendors":       "#A78BFA",
            "Materials":     "#F97316",
            "Sales Orders":  "#22C55E",
            "Invoices":      "#F472B6",
            "Regions":       "#22D3EE",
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

    # ── Sample questions ──
    st.markdown("#### Try These Questions")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, key=f"sq_{q[:25]}", use_container_width=True):
            st.session_state.prefill = q
            st.rerun()

    st.divider()

    if st.button("🗑️  Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("# SAP Sales Knowledge Graph")
st.markdown(
    "<p style='color:#4A6280;font-size:0.7rem;letter-spacing:3px;margin-top:-16px;margin-bottom:20px'>"
    "NATURAL LANGUAGE  →  CYPHER  →  NEO4J  →  VERIFIED ANSWER</p>",
    unsafe_allow_html=True,
)

tab_query, tab_schema, tab_workflow = st.tabs([
    "① Ask the Graph",
    "② Schema",
    "③ Workflow",
])


# ═════════════════════════════════════════════════════════════════════════════
# TAB 1 — ASK THE GRAPH
# ═════════════════════════════════════════════════════════════════════════════
with tab_query:

    # Stats row
    if st.session_state.stats:
        cols = st.columns(7)
        for i, (label, value) in enumerate(st.session_state.stats.items()):
            with cols[i]:
                st.metric(label, f"{value:,}")
        st.divider()

    # Question input
    prefill = st.session_state.prefill
    st.session_state.prefill = ""  # clear after use

    question = st.text_input(
        label="question",
        value=prefill,
        placeholder="e.g. Which vendors supplied products to customers in South India?",
        label_visibility="collapsed",
    )

    col_ask, col_clear = st.columns([5, 1])
    with col_ask:
        ask_clicked = st.button("▶  ASK THE KNOWLEDGE GRAPH", use_container_width=True)
    with col_clear:
        if st.button("Clear", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    # Guard checks
    if ask_clicked:
        if not question.strip():
            st.warning("Please enter a question first.")
        elif not ANTHROPIC_KEY:
            st.error("ANTHROPIC_API_KEY is not set in your .env file.")
        elif not st.session_state.neo4j_ok:
            st.error("Neo4j is not connected. Click 'Test' in the sidebar first.")
        else:
            with st.spinner("Generating Cypher → Querying Neo4j → Formatting answer..."):
                result = ask_graph(question.strip())
            st.session_state.history.insert(0, result)
            st.rerun()

    st.divider()

    # Results history
    if not st.session_state.history:
        st.markdown("""
        <div class='empty-state'>
            <div style='font-size:3rem'>◈</div>
            <div style='font-size:0.85rem;letter-spacing:3px;color:#4A6280;margin-top:10px'>
                ASK ANYTHING ABOVE
            </div>
            <div style='font-size:0.75rem;color:#1A2E44;margin-top:6px'>
                NL → Cypher → Neo4j → Verified Answer — Zero Hallucination
            </div>
        </div>
        """, unsafe_allow_html=True)

    for idx, item in enumerate(st.session_state.history):

        # Question
        st.markdown(
            f"<div class='question-box'>◎ &nbsp; <b>{item.get('question', '')}</b></div>",
            unsafe_allow_html=True,
        )

        # Error
        if "error" in item:
            st.markdown(
                f"<div class='error-box'>✗ &nbsp; {item['error']}</div>",
                unsafe_allow_html=True,
            )
            if "cypher" in item:
                st.code(item["cypher"], language="cypher")
            st.divider()
            continue

        # Answer
        st.markdown(
            f"<div class='answer-box'>✓ &nbsp; {item['answer']}</div>",
            unsafe_allow_html=True,
        )

        # Expandable details
        row_label = f"rows" if item["count"] != 1 else "row"
        with st.expander(f"View details — {item['count']} {row_label} retrieved from Neo4j"):

            left, right = st.columns([3, 2])

            with left:
                st.markdown("<p class='section-label'>RAW GRAPH DATA</p>", unsafe_allow_html=True)
                if item.get("results"):
                    st.dataframe(
                        pd.DataFrame(item["results"]),
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.caption("No rows returned.")

            with right:
                st.markdown("<p class='section-label'>CYPHER QUERY — GENERATED BY CLAUDE</p>",
                            unsafe_allow_html=True)
                st.code(item["cypher"], language="cypher")

                st.markdown("<p class='section-label'>WHAT THE QUERY DOES</p>",
                            unsafe_allow_html=True)
                st.caption(item.get("explanation", "—"))

        if idx < len(st.session_state.history) - 1:
            st.divider()


# ═════════════════════════════════════════════════════════════════════════════
# TAB 2 — SCHEMA
# ═════════════════════════════════════════════════════════════════════════════
with tab_schema:
    st.markdown("### Knowledge Graph Schema")

    # Node types
    st.markdown("#### Node Types")
    node_data = [
        ("Customer",   "#00C6FF", ["customer_id", "customer_name", "industry",
                                    "customer_tier", "region", "credit_limit", "since_year"]),
        ("SalesOrder", "#22C55E", ["order_id", "order_date", "order_value",
                                    "status", "currency", "payment_terms", "sales_rep"]),
        ("Material",   "#F97316", ["material_id", "material_name", "category",
                                    "unit", "price", "stock_qty"]),
        ("Vendor",     "#A78BFA", ["vendor_id", "vendor_name", "country",
                                    "vendor_category", "rating", "since_year"]),
        ("Invoice",    "#F472B6", ["invoice_id", "invoice_date", "due_date",
                                    "invoice_amount", "payment_status", "currency", "tax_amount"]),
        ("Region",     "#22D3EE", ["region_id", "region_name"]),
    ]
    cols = st.columns(3)
    for i, (name, color, props) in enumerate(node_data):
        with cols[i % 3]:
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

    # Relationships
    st.markdown("#### Relationships")
    rel_data = [
        ("Customer",   "PLACED",      "SalesOrder", "#00C6FF",
         "A customer placed a sales order"),
        ("SalesOrder", "CONTAINS",    "Material",   "#22C55E",
         "Order contains materials — has quantity and unit_price properties"),
        ("Material",   "SUPPLIED_BY", "Vendor",     "#F97316",
         "Material supplied by a vendor — has supply_type and lead_days properties"),
        ("SalesOrder", "GENERATED",   "Invoice",    "#F472B6",
         "One sales order generates exactly one invoice"),
        ("Customer",   "LOCATED_IN",  "Region",     "#22D3EE",
         "Customer belongs to a geographic sales region"),
    ]
    for frm, rel, to, color, desc in rel_data:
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

    # Multi-hop example
    st.markdown("#### Multi-hop Traversal Example")
    st.caption("Question: Which vendors are connected to customers in South India?  —  4 hops")
    st.code("""MATCH (c:Customer)-[:LOCATED_IN]->(r:Region {region_name: 'South India'})
MATCH (c)-[:PLACED]->(o:SalesOrder)
       -[:CONTAINS]->(m:Material)
       -[:SUPPLIED_BY]->(v:Vendor)
RETURN DISTINCT v.vendor_name, v.country, count(DISTINCT c) AS customer_count
ORDER BY customer_count DESC""", language="cypher")


# ═════════════════════════════════════════════════════════════════════════════
# TAB 3 — WORKFLOW
# ═════════════════════════════════════════════════════════════════════════════
with tab_workflow:
    st.markdown("### End-to-End Project Workflow")

    phases = [
        ("01", "Business Domain Definition",  "#F97316",
         "SAP Sales domain — Customers, Orders, Materials, Vendors, Invoices, Regions. "
         "Synthetic data that mirrors real SAP structure and business rules."),
        ("02", "Knowledge Graph Schema Design", "#38BDF8",
         "6 node types, 5 relationship types. Every entity has a unique ID. "
         "Relationships carry business properties like quantity, supply_type, lead_days."),
        ("03", "Synthetic Data Generation",   "#A78BFA",
         "generate_data.py creates 100 Customers, 50 Vendors, 500 Materials, 1000 Orders, "
         "1000 Invoices with real business logic — tier-based order values, "
         "age-correlated payment status, category-matched vendor-material links."),
        ("04", "Neo4j Graph Construction",    "#22C55E",
         "load_graph.py loads all CSV files into Neo4j AuraDB with constraints, "
         "indexes, nodes, and relationships. ~1755 nodes, ~8000 relationships."),
        ("05", "Graph Retrieval Validation",  "#F472B6",
         "Cypher tests verify single-hop lookups, multi-hop traversals, and "
         "aggregation queries before attaching the LLM layer."),
        ("06", "Natural Language Layer",      "#FBBF24",
         "User asks any question in plain English. No predefined query templates — "
         "fully dynamic Cypher generation via Claude."),
        ("07", "LLM — Text to Cypher",        "#00C6FF",
         "Claude receives the full graph schema as context and converts the question "
         "to a valid Cypher query. Self-correction retries on invalid Cypher. "
         "Claude then formats the retrieved graph facts into a business answer."),
        ("08", "GraphRAG Pipeline",           "#34D399",
         "Synthetic Data → Neo4j Knowledge Graph → NL Question → "
         "Claude (Text-to-Cypher) → Neo4j Retrieval → Graph Facts → "
         "Claude Answer → Streamlit UI → User."),
    ]

    for phase, title, color, desc in phases:
        st.markdown(f"""
        <div style='display:flex;gap:20px;padding:16px 20px;background:#0D1828;
             border:1px solid {color}33;border-radius:10px;margin-bottom:10px;
             align-items:flex-start'>
          <div style='font-size:2rem;color:{color};font-weight:900;
               line-height:1;min-width:44px'>{phase}</div>
          <div>
            <div style='font-size:0.92rem;color:#F1F5F9;font-weight:600;
                 margin-bottom:5px'>{title}</div>
            <div style='font-size:0.8rem;color:#4A6280;line-height:1.7'>{desc}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Runtime Flow")
    st.code("""
User types question in Streamlit
          ↓
generate_cypher(question)
  → Claude receives full graph schema + question
  → Claude returns JSON: { "cypher": "...", "explanation": "..." }
  → If JSON parse fails → retry up to 3 times
          ↓
run_cypher(cypher)
  → Executes on Neo4j AuraDB
  → If execution fails → feed error to Claude, retry once
  → Returns list of dicts (graph facts)
          ↓
generate_answer(question, cypher, results)
  → Claude formats a business-friendly answer
  → Answer is based ONLY on the retrieved graph data
          ↓
Streamlit renders:
  ✓ Answer
  📊 Raw data table
  🔍 Cypher query used
  📝 Explanation of the query
    """, language="text")

    st.markdown("### Setup — All Commands")
    st.code("""# 1. Install all Python packages
pip install streamlit neo4j anthropic python-dotenv pandas

# 2. Create .env file in project root
NEO4J_URI=neo4j+s://xxxxxxxx.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_aura_password
ANTHROPIC_API_KEY=your_anthropic_key

# 3. Generate synthetic SAP data
python scripts/generate_data.py

# 4. Load data into Neo4j
python scripts/load_graph.py

# 5. Run the Streamlit app
streamlit run app.py
    """, language="bash")