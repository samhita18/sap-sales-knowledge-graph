"""
load_graph.py
Phase 4 — Neo4j Knowledge Graph Construction

Run AFTER generate_data.py:
    python scripts/load_graph.py

What it does:
  1. Creates constraints and indexes in Neo4j
  2. Loads all 6 node types from CSV
  3. Creates all 5 relationship types from CSV
  4. Verifies the graph counts
  5. Runs sample Cypher tests (Phase 5 validation)

Requirements:
  pip install neo4j python-dotenv
  Neo4j AuraDB running with credentials in .env
"""

import csv
import os
import sys
from neo4j import GraphDatabase
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
NEO4J_URI      = os.getenv("NEO4J_URI",      "bolt://localhost:7687")
NEO4J_USER     = os.getenv("NEO4J_USER",     "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
DATA_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def load_csv(filename):
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File not found: {path}\n"
            "Run generate_data.py first."
        )
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── Neo4j loader class ────────────────────────────────────────────────────────
class GraphLoader:

    def __init__(self):
        self.driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASSWORD),
            max_connection_lifetime=3600,
        )

    def close(self):
        self.driver.close()

    def run(self, query, params=None):
        with self.driver.session() as s:
            return s.run(query, params or {})

    def run_batch(self, query, rows, batch_size=500):
        """Run a Cypher query in batches to avoid memory issues."""
        total = len(rows)
        loaded = 0
        for i in range(0, total, batch_size):
            batch = rows[i : i + batch_size]
            with self.driver.session() as s:
                s.run(query, {"rows": batch})
            loaded += len(batch)
        print(f"      loaded {loaded} rows")

    # ── Step 1: Schema ────────────────────────────────────────────
    def create_schema(self):
        print("\n[STEP 1] Creating constraints and indexes...")

        constraints = [
            "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Customer)   REQUIRE n.customer_id   IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Vendor)     REQUIRE n.vendor_id     IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Material)   REQUIRE n.material_id   IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (n:SalesOrder) REQUIRE n.order_id      IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Invoice)    REQUIRE n.invoice_id    IS UNIQUE",
            "CREATE CONSTRAINT IF NOT EXISTS FOR (n:Region)     REQUIRE n.region_id     IS UNIQUE",
        ]
        indexes = [
            "CREATE INDEX IF NOT EXISTS FOR (n:Customer)   ON (n.customer_name)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Customer)   ON (n.customer_tier)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Customer)   ON (n.industry)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Material)   ON (n.category)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Material)   ON (n.material_name)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Vendor)     ON (n.vendor_category)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Vendor)     ON (n.country)",
            "CREATE INDEX IF NOT EXISTS FOR (n:SalesOrder) ON (n.status)",
            "CREATE INDEX IF NOT EXISTS FOR (n:SalesOrder) ON (n.order_date)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Invoice)    ON (n.payment_status)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Region)     ON (n.region_name)",
        ]
        for q in constraints + indexes:
            self.run(q)
        print("      done")

    # ── Step 2: Clear (optional) ──────────────────────────────────
    def clear_graph(self):
        print("\n[!] Clearing existing graph data...")
        self.run("MATCH (n) DETACH DELETE n")
        print("      done")

    # ── Step 3: Load nodes ────────────────────────────────────────
    def load_nodes(self):
        print("\n[STEP 2] Loading nodes...")

        print("  → Region")
        self.run_batch(
            """
            UNWIND $rows AS r
            MERGE (n:Region {region_id: r.region_id})
            SET n.region_name = r.region_name
            """,
            load_csv("regions.csv"),
        )

        print("  → Customer")
        self.run_batch(
            """
            UNWIND $rows AS r
            MERGE (n:Customer {customer_id: r.customer_id})
            SET n.customer_name  = r.customer_name,
                n.industry       = r.industry,
                n.customer_tier  = r.customer_tier,
                n.region         = r.region,
                n.credit_limit   = toInteger(r.credit_limit),
                n.since_year     = toInteger(r.since_year)
            """,
            load_csv("customers.csv"),
        )

        print("  → Vendor")
        self.run_batch(
            """
            UNWIND $rows AS r
            MERGE (n:Vendor {vendor_id: r.vendor_id})
            SET n.vendor_name     = r.vendor_name,
                n.country         = r.country,
                n.vendor_category = r.vendor_category,
                n.rating          = toFloat(r.rating),
                n.since_year      = toInteger(r.since_year)
            """,
            load_csv("vendors.csv"),
        )

        print("  → Material")
        self.run_batch(
            """
            UNWIND $rows AS r
            MERGE (n:Material {material_id: r.material_id})
            SET n.material_name = r.material_name,
                n.category      = r.category,
                n.unit          = r.unit,
                n.price         = toInteger(r.price),
                n.stock_qty     = toInteger(r.stock_qty)
            """,
            load_csv("materials.csv"),
        )

        print("  → SalesOrder")
        self.run_batch(
            """
            UNWIND $rows AS r
            MERGE (n:SalesOrder {order_id: r.order_id})
            SET n.order_date    = r.order_date,
                n.order_value   = toInteger(r.order_value),
                n.status        = r.status,
                n.currency      = r.currency,
                n.payment_terms = r.payment_terms,
                n.sales_rep     = r.sales_rep
            """,
            load_csv("sales_orders.csv"),
        )

        print("  → Invoice")
        self.run_batch(
            """
            UNWIND $rows AS r
            MERGE (n:Invoice {invoice_id: r.invoice_id})
            SET n.invoice_date   = r.invoice_date,
                n.due_date       = r.due_date,
                n.invoice_amount = toInteger(r.invoice_amount),
                n.payment_status = r.payment_status,
                n.currency       = r.currency,
                n.tax_amount     = toInteger(r.tax_amount)
            """,
            load_csv("invoices.csv"),
        )

    # ── Step 4: Load relationships ────────────────────────────────
    def load_relationships(self):
        print("\n[STEP 3] Loading relationships...")

        print("  → Customer -[:PLACED]-> SalesOrder")
        self.run_batch(
            """
            UNWIND $rows AS r
            MATCH (c:Customer   {customer_id: r.customer_id})
            MATCH (s:SalesOrder {order_id:    r.order_id})
            MERGE (c)-[:PLACED]->(s)
            """,
            load_csv("customer_order.csv"),
        )

        print("  → SalesOrder -[:CONTAINS]-> Material")
        self.run_batch(
            """
            UNWIND $rows AS r
            MATCH (s:SalesOrder {order_id:    r.order_id})
            MATCH (m:Material   {material_id: r.material_id})
            MERGE (s)-[rel:CONTAINS]->(m)
            SET rel.quantity   = toInteger(r.quantity),
                rel.unit_price = toInteger(r.unit_price)
            """,
            load_csv("order_material.csv"),
        )

        print("  → Material -[:SUPPLIED_BY]-> Vendor")
        self.run_batch(
            """
            UNWIND $rows AS r
            MATCH (m:Material {material_id: r.material_id})
            MATCH (v:Vendor   {vendor_id:   r.vendor_id})
            MERGE (m)-[rel:SUPPLIED_BY]->(v)
            SET rel.supply_type = r.supply_type,
                rel.lead_days   = toInteger(r.lead_days)
            """,
            load_csv("material_vendor.csv"),
        )

        print("  → SalesOrder -[:GENERATED]-> Invoice")
        self.run_batch(
            """
            UNWIND $rows AS r
            MATCH (s:SalesOrder {order_id:   r.order_id})
            MATCH (i:Invoice    {invoice_id: r.invoice_id})
            MERGE (s)-[:GENERATED]->(i)
            """,
            load_csv("order_invoice.csv"),
        )

        print("  → Customer -[:LOCATED_IN]-> Region")
        self.run_batch(
            """
            UNWIND $rows AS r
            MATCH (c:Customer {customer_id: r.customer_id})
            MATCH (r2:Region  {region_id:   r.region_id})
            MERGE (c)-[:LOCATED_IN]->(r2)
            """,
            load_csv("customer_region.csv"),
        )

    # ── Step 5: Verify ────────────────────────────────────────────
    def verify(self):
        print("\n[STEP 4] Verifying graph...")

        checks = [
            ("Customer nodes",    "MATCH (n:Customer)   RETURN count(n) AS c"),
            ("Vendor nodes",      "MATCH (n:Vendor)     RETURN count(n) AS c"),
            ("Material nodes",    "MATCH (n:Material)   RETURN count(n) AS c"),
            ("SalesOrder nodes",  "MATCH (n:SalesOrder) RETURN count(n) AS c"),
            ("Invoice nodes",     "MATCH (n:Invoice)    RETURN count(n) AS c"),
            ("Region nodes",      "MATCH (n:Region)     RETURN count(n) AS c"),
            ("PLACED rels",       "MATCH ()-[r:PLACED]->()      RETURN count(r) AS c"),
            ("CONTAINS rels",     "MATCH ()-[r:CONTAINS]->()    RETURN count(r) AS c"),
            ("SUPPLIED_BY rels",  "MATCH ()-[r:SUPPLIED_BY]->() RETURN count(r) AS c"),
            ("GENERATED rels",    "MATCH ()-[r:GENERATED]->()   RETURN count(r) AS c"),
            ("LOCATED_IN rels",   "MATCH ()-[r:LOCATED_IN]->()  RETURN count(r) AS c"),
        ]

        all_ok = True
        for label, query in checks:
            # open a fresh session per query to avoid result-consumed error
            with self.driver.session() as s:
                record = s.run(query).single()
                count  = record["c"] if record else 0
            icon = "✓" if count > 0 else "✗"
            if count == 0:
                all_ok = False
            print(f"    {icon}  {label:<22} {count:>6,}")

        print()
        if all_ok:
            print("  All checks passed. Graph is ready.")
        else:
            print("  Some checks failed. Check your CSV files and Neo4j connection.")

    # ── Step 6: Sample Cypher tests (Phase 5) ────────────────────
    def run_validation_queries(self):
        print("\n[STEP 5] Running validation Cypher queries...")

        tests = [
            (
                "Products purchased by a customer",
                """
                MATCH (c:Customer)-[:PLACED]->(o:SalesOrder)-[:CONTAINS]->(m:Material)
                RETURN c.customer_name, m.material_name
                LIMIT 3
                """,
            ),
            (
                "Vendors supplying a material",
                """
                MATCH (m:Material)-[:SUPPLIED_BY]->(v:Vendor)
                RETURN m.material_name, v.vendor_name, v.country
                LIMIT 3
                """,
            ),
            (
                "Invoices for a customer",
                """
                MATCH (c:Customer)-[:PLACED]->(o:SalesOrder)-[:GENERATED]->(i:Invoice)
                RETURN c.customer_name, i.invoice_id, i.invoice_amount, i.payment_status
                LIMIT 3
                """,
            ),
            (
                "Customers in South India",
                """
                MATCH (c:Customer)-[:LOCATED_IN]->(r:Region {region_name: 'South India'})
                RETURN c.customer_name, c.industry
                LIMIT 3
                """,
            ),
            (
                "4-hop: Vendors linked to South India customers",
                """
                MATCH (c:Customer)-[:LOCATED_IN]->(r:Region {region_name: 'South India'})
                MATCH (c)-[:PLACED]->(o:SalesOrder)-[:CONTAINS]->(m:Material)-[:SUPPLIED_BY]->(v:Vendor)
                RETURN DISTINCT v.vendor_name, v.country
                LIMIT 3
                """,
            ),
            (
                "Revenue by region",
                """
                MATCH (c:Customer)-[:LOCATED_IN]->(r:Region)
                MATCH (c)-[:PLACED]->(o:SalesOrder)
                RETURN r.region_name, sum(o.order_value) AS total_revenue
                ORDER BY total_revenue DESC
                """,
            ),
        ]

        for title, cypher in tests:
            print(f"\n  ▸ {title}")
            try:
                with self.driver.session() as s:
                    results = s.run(cypher).data()
                for row in results[:3]:
                    print(f"    {row}")
            except Exception as e:
                print(f"    ERROR: {e}")

        print()


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("SAP Sales Knowledge Graph — Neo4j Loader")
    print("=" * 50)

    loader = GraphLoader()

    try:
        loader.create_schema()

        if "--fresh" in sys.argv:
            loader.clear_graph()

        loader.load_nodes()
        loader.load_relationships()
        loader.verify()
        loader.run_validation_queries()

        print("Graph construction complete.")
        print("   You can now run:  streamlit run app.py")

    except FileNotFoundError as e:
        print(f"\n✗  {e}")
    except Exception as e:
        print(f"\n✗  Error: {e}")
        print("   Make sure Neo4j is running and .env credentials are correct.")
    finally:
        loader.close()