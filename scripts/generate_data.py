"""
generate_data.py
Phase 3 — Synthetic SAP Sales Data Generator

Run this first:
    python scripts/generate_data.py

Creates 11 CSV files in the /data folder.
Business logic enforced:
  - Customer tier affects order value range
  - Invoice payment status correlated with order age
  - Vendors only supply materials in their category
  - Every invoice links to exactly one sales order
"""

import csv
import os
import random
from datetime import datetime, timedelta

random.seed(42)

# ── Output folder ─────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ── Reference data ────────────────────────────────────────────────────────────
REGIONS = [
    ("R001", "North India"),
    ("R002", "South India"),
    ("R003", "East India"),
    ("R004", "West India"),
    ("R005", "Central India"),
]

INDUSTRIES = [
    "Manufacturing", "Retail", "Pharmaceuticals", "Automotive",
    "Electronics", "FMCG", "Textiles", "Construction", "IT Services", "Energy",
]

TIERS = ["Platinum", "Gold", "Silver", "Bronze"]

MATERIAL_CATEGORIES = {
    "Electronics":   ["Laptop", "Server", "Router", "Switch", "Monitor",
                      "UPS", "Keyboard", "Webcam", "SSD", "RAM"],
    "Mechanical":    ["Steel Pipe", "Bearing", "Gasket", "Valve", "Pump",
                      "Motor", "Gear", "Shaft", "Bolt Set", "Flange"],
    "Chemicals":     ["Solvent", "Adhesive", "Lubricant", "Coating", "Resin",
                      "Catalyst", "Polymer", "Acid", "Base", "Dye"],
    "Packaging":     ["Cardboard Box", "Bubble Wrap", "Shrink Film", "Pallet",
                      "Label Roll", "Tape", "Foam Sheet", "Pouch", "Drum", "Crate"],
    "Office":        ["Paper Ream", "Printer Ink", "Stapler", "File Cabinet",
                      "Whiteboard", "Marker Set", "Chair", "Desk", "Shredder", "Scanner"],
    "Raw Materials": ["Iron Ore", "Copper Wire", "Aluminum Sheet", "Rubber Block",
                      "Timber Log", "Glass Sheet", "Fabric Roll", "Clay", "Sand", "Plastic Pellet"],
}

VENDOR_CATEGORIES = list(MATERIAL_CATEGORIES.keys())

COMPANY_PREFIXES = ["Asterion", "Bluepeak", "Corvana", "Deltrix", "Everwell",
                    "Fenmore", "Granite", "Helix", "Ironwood", "Juniper",
                    "Kestrel", "Lumen", "Meridian", "Northgate", "Orion"]
COMPANY_SUFFIXES = ["Industries", "Corp", "Ltd", "Solutions",
                    "Enterprises", "Systems", "Group", "Works", "Technologies"]
VENDOR_PREFIXES  = ["Global", "Prime", "Apex", "National", "Excel",
                    "United", "Pioneer", "Metro", "Allied", "Supreme"]
VENDOR_SUFFIXES  = ["Supplies", "Traders", "Distributors", "Exports",
                    "Imports", "Trading Co", "Wholesale", "Agencies", "Depot", "Hub"]
COUNTRIES        = ["India", "Germany", "China", "USA", "Japan",
                    "South Korea", "Taiwan", "Italy", "France", "Netherlands"]

ORDER_STATUSES   = ["Completed", "Processing", "Shipped", "Cancelled", "On Hold"]
PAYMENT_STATUSES = ["Paid", "Pending", "Overdue", "Partially Paid"]

TIER_VALUE = {
    "Platinum": (500000, 5000000),
    "Gold":     (100000, 1000000),
    "Silver":   (20000,  250000),
    "Bronze":   (5000,   50000),
}

# ── Helpers ───────────────────────────────────────────────────────────────────
def rand_date(days_ago_min=0, days_ago_max=730):
    offset = random.randint(days_ago_min, days_ago_max)
    return (datetime.today() - timedelta(days=offset)).strftime("%Y-%m-%d")

def days_since(date_str):
    return (datetime.today() - datetime.strptime(date_str, "%Y-%m-%d")).days

def write_csv(filename, rows, headers):
    path = os.path.join(DATA_DIR, filename)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  ✓  {filename:<30} {len(rows)} rows")

# ── NODES ─────────────────────────────────────────────────────────────────────

# 1. Regions
regions = [
    {"region_id": rid, "region_name": rname}
    for rid, rname in REGIONS
]
write_csv("regions.csv", regions, ["region_id", "region_name"])


# 2. Customers (100)
customers = []
for i in range(1, 101):
    prefix = random.choice(COMPANY_PREFIXES)
    suffix = random.choice(COMPANY_SUFFIXES)
    customers.append({
        "customer_id":   f"CUST{i:04d}",
        "customer_name": f"{prefix} {suffix} {i:03d}",
        "industry":      random.choice(INDUSTRIES),
        "customer_tier": random.choices(TIERS, weights=[10, 25, 40, 25])[0],
        "region":        random.choice(REGIONS)[1],
        "credit_limit":  random.choice([100000, 250000, 500000, 1000000, 2000000]),
        "since_year":    random.randint(2010, 2022),
    })
write_csv("customers.csv", customers,
          ["customer_id", "customer_name", "industry", "customer_tier",
           "region", "credit_limit", "since_year"])


# 3. Vendors (50)
vendors = []
for i in range(1, 51):
    cat = random.choice(VENDOR_CATEGORIES)
    vendors.append({
        "vendor_id":       f"VEND{i:04d}",
        "vendor_name":     f"{random.choice(VENDOR_PREFIXES)} {random.choice(VENDOR_SUFFIXES)} {i:03d}",
        "country":         random.choice(COUNTRIES),
        "vendor_category": cat,
        "rating":          round(random.uniform(3.0, 5.0), 1),
        "since_year":      random.randint(2005, 2020),
    })
write_csv("vendors.csv", vendors,
          ["vendor_id", "vendor_name", "country", "vendor_category", "rating", "since_year"])

# Map vendor_id → category for later use
vendor_by_cat = {}
for v in vendors:
    vendor_by_cat.setdefault(v["vendor_category"], []).append(v["vendor_id"])


# 4. Materials (500)
materials = []
PRICE_RANGE = {
    "Electronics":   (5000,  150000),
    "Mechanical":    (500,   25000),
    "Chemicals":     (200,   8000),
    "Packaging":     (50,    2000),
    "Office":        (100,   15000),
    "Raw Materials": (1000,  30000),
}
VARIANTS = ["Pro", "Plus", "Standard", "HD", "Industrial", "Premium", "Basic", "Advanced"]

for i in range(1, 501):
    cat   = random.choice(VENDOR_CATEGORIES)
    name  = random.choice(MATERIAL_CATEGORIES[cat])
    lo, hi = PRICE_RANGE[cat]
    materials.append({
        "material_id":   f"MAT{i:05d}",
        "material_name": f"{name} {random.choice(VARIANTS)}-{i}",
        "category":      cat,
        "unit":          random.choice(["PCS", "KG", "LTR", "MTR", "BOX", "SET", "ROLL", "DRUM"]),
        "price":         random.randint(lo, hi),
        "stock_qty":     random.randint(0, 5000),
    })
write_csv("materials.csv", materials,
          ["material_id", "material_name", "category", "unit", "price", "stock_qty"])


# 5. Sales Orders (1000)
cust_tier = {c["customer_id"]: c["customer_tier"] for c in customers}
sales_orders = []

for i in range(1, 1001):
    cust    = random.choice(customers)
    cid     = cust["customer_id"]
    tier    = cust_tier[cid]
    lo, hi  = TIER_VALUE[tier]
    odate   = rand_date(0, 730)
    age     = days_since(odate)

    if age > 365:
        status = random.choices(ORDER_STATUSES, weights=[70, 5, 10, 10, 5])[0]
    elif age > 90:
        status = random.choices(ORDER_STATUSES, weights=[40, 25, 20, 10, 5])[0]
    else:
        status = random.choices(ORDER_STATUSES, weights=[10, 50, 30, 5, 5])[0]

    sales_orders.append({
        "order_id":      f"SO{i:06d}",
        "order_date":    odate,
        "order_value":   random.randint(lo, hi),
        "status":        status,
        "currency":      "INR",
        "payment_terms": random.choice(["NET30", "NET60", "NET90", "IMMEDIATE"]),
        "sales_rep":     f"SR{random.randint(1, 20):03d}",
    })
write_csv("sales_orders.csv", sales_orders,
          ["order_id", "order_date", "order_value", "status",
           "currency", "payment_terms", "sales_rep"])


# 6. Invoices (1000) — one per order
invoices = []
for i, so in enumerate(sales_orders, 1):
    age      = days_since(so["order_date"])
    inv_date = (datetime.strptime(so["order_date"], "%Y-%m-%d")
                + timedelta(days=random.randint(1, 15))).strftime("%Y-%m-%d")
    due_date = (datetime.strptime(inv_date, "%Y-%m-%d")
                + timedelta(days=30)).strftime("%Y-%m-%d")

    if so["status"] == "Cancelled":
        pay_status = "Paid"
    elif age > 180:
        pay_status = random.choices(PAYMENT_STATUSES, weights=[75, 10, 10, 5])[0]
    elif age > 60:
        pay_status = random.choices(PAYMENT_STATUSES, weights=[40, 30, 15, 15])[0]
    else:
        pay_status = random.choices(PAYMENT_STATUSES, weights=[15, 55, 5, 25])[0]

    amt = int(so["order_value"] * random.uniform(0.95, 1.05))
    invoices.append({
        "invoice_id":     f"INV{i:06d}",
        "invoice_date":   inv_date,
        "due_date":       due_date,
        "invoice_amount": amt,
        "payment_status": pay_status,
        "currency":       "INR",
        "tax_amount":     int(amt * 0.18),
    })
write_csv("invoices.csv", invoices,
          ["invoice_id", "invoice_date", "due_date", "invoice_amount",
           "payment_status", "currency", "tax_amount"])


# ── RELATIONSHIPS ─────────────────────────────────────────────────────────────

# customer_order — Customer PLACED SalesOrder
cust_order = [
    {"customer_id": random.choice(customers)["customer_id"],
     "order_id":    so["order_id"]}
    for so in sales_orders
]
write_csv("customer_order.csv", cust_order, ["customer_id", "order_id"])


# order_material — SalesOrder CONTAINS Material (2-6 line items per order)
order_material = []
for so in sales_orders:
    chosen = random.sample(materials, random.randint(2, 6))
    for mat in chosen:
        order_material.append({
            "order_id":    so["order_id"],
            "material_id": mat["material_id"],
            "quantity":    random.randint(1, 100),
            "unit_price":  mat["price"],
        })
write_csv("order_material.csv", order_material,
          ["order_id", "material_id", "quantity", "unit_price"])


# material_vendor — Material SUPPLIED_BY Vendor (category matched)
material_vendor = []
for mat in materials:
    cat  = mat["category"]
    pool = vendor_by_cat.get(cat, [v["vendor_id"] for v in vendors])
    n    = random.choices([1, 2], weights=[60, 40])[0]
    for idx, vid in enumerate(random.sample(pool, min(n, len(pool)))):
        material_vendor.append({
            "material_id": mat["material_id"],
            "vendor_id":   vid,
            "supply_type": "Primary" if idx == 0 else "Secondary",
            "lead_days":   random.randint(3, 45),
        })
write_csv("material_vendor.csv", material_vendor,
          ["material_id", "vendor_id", "supply_type", "lead_days"])


# order_invoice — SalesOrder GENERATED Invoice (1:1)
order_invoice = [
    {"order_id": so["order_id"], "invoice_id": f"INV{i:06d}"}
    for i, so in enumerate(sales_orders, 1)
]
write_csv("order_invoice.csv", order_invoice, ["order_id", "invoice_id"])


# customer_region — Customer LOCATED_IN Region
region_id_map = {rname: rid for rid, rname in REGIONS}
customer_region = [
    {"customer_id": c["customer_id"],
     "region_id":   region_id_map.get(c["region"], "R001")}
    for c in customers
]
write_csv("customer_region.csv", customer_region, ["customer_id", "region_id"])


# ── Summary ───────────────────────────────────────────────────────────────────
print()
print("── DATA GENERATION COMPLETE ──────────────────")
print(f"  Nodes:")
print(f"    Regions:      {len(regions)}")
print(f"    Customers:    {len(customers)}")
print(f"    Vendors:      {len(vendors)}")
print(f"    Materials:    {len(materials)}")
print(f"    Sales Orders: {len(sales_orders)}")
print(f"    Invoices:     {len(invoices)}")
print(f"  Relationships:")
print(f"    customer_order:   {len(cust_order)}")
print(f"    order_material:   {len(order_material)}")
print(f"    material_vendor:  {len(material_vendor)}")
print(f"    order_invoice:    {len(order_invoice)}")
print(f"    customer_region:  {len(customer_region)}")
print(f"  All files saved to: /data/")