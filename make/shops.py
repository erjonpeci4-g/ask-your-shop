"""Turns open shop data into many differently shaped databases.

Each source is first read into one plain frame, a row for every line on a receipt. From that frame, `build` writes
a SQLite file in one of three shapes with its own table and column names, so the model learns to read a schema and
not to remember one. The frame is kept: every answer is also worked out from it in pandas, without SQL.

Training sources: Online Retail II (gifts), Chinook (music), Northwind (food), AdventureWorks (bikes).
Never used in training: vending (for choosing settings), coffee, bread and Sakila (for the final test).
"""
import random
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

RAW, OUT = Path("data/raw"), Path("data/shops")


# ---------------------------------------------------------------- sources, one row per receipt line

def gifts(rng):
    d = pd.read_parquet(RAW / f"retail2/{rng.randint(0, 1)}.parquet")
    d = d[~d.Invoice.str.startswith("C") & (d.Quantity > 0) & (d.Price > 0) & d.Description.notna() & d["Customer ID"].notna()]
    d = d[d.Description.str.contains("[A-Z]{3}", regex=True) & ~d.StockCode.isin(["POST", "DOT", "M", "BANK CHARGES"])]
    top = d.Description.value_counts().index[:900].tolist()
    d = d[d.Description.isin(rng.sample(top, rng.choice([60, 120, 250])))]
    return pd.DataFrame(dict(
        order_id=d.Invoice.astype(int), when=d.InvoiceDate, product=d.Description.str.strip(), qty=d.Quantity.astype(int),
        price=d.Price, customer="Customer " + d["Customer ID"].astype(int).astype(str), country=d.Country))


def music(rng):
    c = sqlite3.connect(RAW / "chinook.sqlite")
    d = pd.read_sql("""SELECT i.InvoiceId order_id, i.InvoiceDate "when", t.Name product, g.Name category, ar.Name supplier,
        l.Quantity qty, l.UnitPrice price, c.FirstName || ' ' || c.LastName customer, i.BillingCity city,
        i.BillingCountry country, e.FirstName || ' ' || e.LastName staff
        FROM InvoiceLine l JOIN Invoice i USING(InvoiceId) JOIN Track t USING(TrackId) JOIN Genre g USING(GenreId)
        JOIN Album al USING(AlbumId) JOIN Artist ar USING(ArtistId) JOIN Customer c USING(CustomerId)
        JOIN Employee e ON e.EmployeeId = c.SupportRepId""", c)
    d["when"] = pd.to_datetime(d["when"])
    return d


def food(rng):
    c = sqlite3.connect(RAW / "northwind.sqlite")
    d = pd.read_sql("""SELECT o.OrderID order_id, o.OrderDate "when", p.ProductName product, k.CategoryName category,
        s.CompanyName supplier, l.Quantity qty, l.UnitPrice price, l.Discount discount, c.CompanyName customer,
        c.City city, c.Country country, e.FirstName || ' ' || e.LastName staff, p.UnitsInStock stock, p.ReorderLevel reorder
        FROM "Order Details" l JOIN Orders o USING(OrderID) JOIN Products p USING(ProductID)
        JOIN Categories k USING(CategoryID) JOIN Suppliers s ON s.SupplierID = p.SupplierID
        JOIN Customers c ON c.CustomerID = o.CustomerID JOIN Employees e ON e.EmployeeID = o.EmployeeID""", c)
    d["when"] = pd.to_datetime(d["when"], format="mixed")
    year = rng.randint(2013, 2022)
    d = d[d["when"].dt.year.isin([year, year + 1])]
    # This copy of Northwind sells every product on almost every order; keep a few lines of each, as a real shop would.
    return d.sample(frac=0.12, random_state=rng.randint(0, 10**6)).sort_values(["when", "order_id"])


def bikes(rng):
    f = lambda n, cols: pd.read_csv(RAW / f"aw/{n}.csv", sep="\t", header=None, usecols=list(cols), low_memory=False)[
        list(cols)].rename(columns=cols)
    line = f("SalesOrderDetail", {0: "order_id", 3: "qty", 4: "pid", 6: "price", 7: "discount"})
    head = f("SalesOrderHeader", {0: "order_id", 2: "when", 10: "cid", 11: "sid", 12: "tid"})
    prod = f("Product", {0: "pid", 1: "product", 6: "reorder", 8: "cost", 9: "list", 18: "sub"})
    sub = f("ProductSubcategory", {0: "sub", 1: "cat", 2: "subcategory"})
    cat = f("ProductCategory", {0: "cat", 1: "category"})
    ter = f("SalesTerritory", {0: "tid", 1: "region", 2: "country"})
    inv = f("ProductInventory", {0: "pid", 4: "stock"}).groupby("pid", as_index=False).stock.sum()
    d = (line.merge(head).merge(prod, on="pid").merge(sub, on="sub").merge(cat, on="cat").merge(ter, on="tid")
         .merge(inv, on="pid", how="left"))
    d["customer"] = "AW" + d.cid.astype(int).astype(str)
    d["country"] = d.country.map(dict(US="United States", CA="Canada", FR="France", DE="Germany", AU="Australia", GB="United Kingdom"))
    d["when"], d["stock"] = pd.to_datetime(d["when"]), d.stock.fillna(0).astype(int)
    d["discount"] = pd.to_numeric(d.discount).fillna(0)
    keep = pd.Series(d.order_id.unique()).sample(frac=0.3, random_state=rng.randint(0, 10**6))
    return d[d.order_id.isin(keep)][["order_id", "when", "product", "category", "qty", "price", "discount", "customer", "region",
                                    "country", "stock", "reorder", "cost"]].sort_values(["when", "order_id"])


def vending():
    d = pd.read_csv(RAW / "vending/index_1.csv")
    return pd.DataFrame(dict(order_id=range(1, len(d) + 1), when=pd.to_datetime(d.datetime, format="mixed").dt.floor("s"),
                             product=d.coffee_name, qty=1, price=d.money, payment=d.cash_type, customer=d.card))


def coffee():
    d = pd.read_csv(RAW / "coffee/coffee-shop-sales-revenue.csv", sep="|")
    return pd.DataFrame(dict(order_id=d.transaction_id, when=pd.to_datetime(d.transaction_date + " " + d.transaction_time),
                             product=d.product_detail, kind=d.product_type, category=d.product_category, qty=d.transaction_qty,
                             price=d.unit_price, store=d.store_location))


def bread():
    d = pd.read_csv(RAW / "bread/bread basket.csv")
    return pd.DataFrame(dict(order_id=d.Transaction, when=pd.to_datetime(d.date_time, format="%d-%m-%Y %H:%M"),
                             product=d.Item, qty=1))


SOURCES = dict(gifts=gifts, music=music, food=food, bikes=bikes)


# ---------------------------------------------------------------- a shop: a file, and how to reach each fact in it

@dataclass
class Shop:
    name: str
    path: str
    today: str
    at: dict                      # fact -> (table alias, SQL)
    froms: dict                   # alias -> quoted table name
    joins: dict = field(default_factory=dict)  # alias -> (parent alias, condition)
    root: str = "l"
    unclear: list = field(default_factory=list)  # facts it holds only partly: never asked about
    products: str = ""            # alias of a table listing every product, if there is one
    frame: pd.DataFrame = None

    def has(self, *facts):
        return all(f in self.at for f in facts)

    def source(self, facts):
        """FROM and JOINs that reach the given facts, and nothing more."""
        need = {self.at[f][0] for f in facts} or {self.root}
        chain = {}
        for a in need:
            path = [a]
            while path[-1] in self.joins:
                path.append(self.joins[path[-1]][0])
            chain[a] = path
        common = [x for x in chain[next(iter(need))] if all(x in c for c in chain.values())]
        top = common[0]
        used = []
        for c in chain.values():
            for x in reversed(c[:c.index(top)]):
                if x not in used:
                    used.append(x)
        sql = self.froms[top] + (f" {top}" if len(self.froms) > 1 else "")
        for x in used:
            sql += f" JOIN {self.froms[x]} {x} ON {self.joins[x][1]}"
        return sql

    def x(self, fact):
        return self.at[fact][1]


# ---------------------------------------------------------------- names

WORDS = dict(
    line=["sales", "order_items", "order_lines", "receipt_lines", "sale_items", "invoice_lines", "sold_items", "details"],
    flat=["sales", "transactions", "sales_export", "receipts", "orders", "sales_data", "till", "all_sales"],
    head=["orders", "invoices", "receipts", "tickets", "purchases", "baskets"],
    products=["products", "items", "articles", "stock_list", "catalogue", "product"],
    customers=["customers", "clients", "buyers", "customer", "accounts"],
    staffs=["staff", "employees", "sellers", "team"], categories=["categories", "departments", "groups", "product_types"],
    order_id=["order_id", "invoice_no", "receipt_no", "ticket", "order_number", "bill_id", "transaction_id"],
    when=["date", "sold_at", "order_date", "created", "invoice_date", "purchase_date", "timestamp", "day"],
    product=["product", "item", "description", "product_name", "article", "item_name", "title"],
    category=["category", "department", "product_group", "type", "section"],
    supplier=["supplier", "brand", "vendor", "maker"], qty=["quantity", "qty", "units", "amount", "pieces", "count_sold"],
    price=["price", "unit_price", "price_each", "selling_price", "item_price"],
    total=["total", "line_total", "net_amount", "value", "revenue", "sum"],
    discount=["discount", "discount_rate", "rebate"], customer=["customer", "client", "buyer", "customer_name", "account"],
    city=["city", "town"], country=["country", "ship_country", "land"], region=["region", "territory", "area"],
    staff=["employee", "seller", "served_by", "sales_rep", "cashier"], stock=["stock", "in_stock", "units_in_stock", "on_hand"],
    reorder=["reorder_level", "min_stock", "reorder_at"], cost=["cost", "unit_cost", "purchase_price", "buying_price"],
    payment=["payment", "paid_by", "payment_method"], id=["id"], name=["name"])
SPARE = dict(note=["note", "comment", "remarks"], status=["status", "state"], source=["channel", "source"], vat=["vat_rate", "tax_rate"],
             sku=["sku", "barcode", "code"])


def styler(rng):
    style = rng.choice(["snake", "snake", "camel", "title", "upper", "lower"])

    def f(word):
        parts = word.split("_")
        return dict(snake=word, camel="".join(p.capitalize() for p in parts), title=" ".join(p.capitalize() for p in parts),
                    upper=word.upper(), lower="".join(parts))[style]
    return f


def q(name):
    from shop.prompt import quote
    return quote(name)


def build(name, frame, rng, out=OUT):
    """Writes the frame as a SQLite file with a random shape and random names, and a twin with other numbers in it."""
    d = frame.copy()
    # cut at a random moment, so "today" and "last month" differ from file to file
    days = d["when"].dt.normalize()
    lo, hi = days.min(), days.max()
    cut = lo + (hi - lo) * rng.uniform(0.55, 1.0)
    d = d[days <= cut.normalize()]
    if len(d) > 14_000:
        d = d.tail(14_000)
    for f in ("category", "supplier", "customer", "city", "country", "region", "staff", "stock", "cost", "discount"):
        if f in d and rng.random() < 0.25:
            d = d.drop(columns=f)
    if "stock" not in d and "reorder" in d:
        d = d.drop(columns="reorder")
    if "discount" in d and not d.discount.gt(0).any():
        d = d.drop(columns="discount")
    if "payment" not in d and rng.random() < 0.3:
        pay = {o: rng.choice(["card", "card", "cash", "transfer"]) for o in d.order_id.unique()}
        d["payment"] = d.order_id.map(pay)
    d = d.drop_duplicates(["order_id", "product"])
    d = d.dropna(subset=[f for f in ("customer", "city", "country", "region", "staff", "category", "supplier") if f in d]).reset_index(drop=True)
    for f in ("category", "supplier", "stock", "reorder", "cost"):  # two songs can share a name: one name, one category
        if f in d:
            d[f] = d.groupby("product")[f].transform("first")
    with_time = d["when"].dt.strftime("%H:%M").nunique() > 5 and rng.random() < 0.7
    S, W = styler(rng), {k: rng.choice(v) for k, v in {**WORDS, **SPARE}.items()}
    shape = rng.choice(["flat", "flat", "two", "full", "full"])
    if len(d.columns) < 7 and shape == "full":
        shape = "two"
    total_only = rng.random() < 0.15 and "discount" not in d
    has_total = total_only or rng.random() < 0.2
    spares = [k for k in SPARE if rng.random() < 0.18]

    def write(d, path):
        d = d.copy()
        disc = 1 - d.discount if "discount" in d else 1
        d["total"] = (d.qty * d.price * disc).round(2)
        d["when_text"] = d["when"].dt.strftime("%Y-%m-%d %H:%M:%S" if with_time else "%Y-%m-%d")
        path.unlink(missing_ok=True)
        con = sqlite3.connect(path)
        at, froms, joins, used = {}, {}, {}, set()

        def unique(n):
            while n.lower() in used:
                n += "s" if not n.endswith("s") else "_list"
            used.add(n.lower())
            return n

        def put(alias, table, frame, cols, keys=()):
            """cols: fact or name -> column in the frame"""
            t = unique(S(table))
            names, taken = {}, set()
            for f in cols:
                n = S(W.get(f, f))
                while n.lower() in taken:
                    n += "_2"
                taken.add(n.lower())
                names[f] = n
            defs = []
            for f, src in cols.items():
                kind = "INTEGER" if pd.api.types.is_integer_dtype(frame[src]) else "REAL" if pd.api.types.is_float_dtype(frame[src]) else "TEXT"
                pk = " PRIMARY KEY" if keys and f == "id" else ""
                defs.append(f'"{names[f]}" {kind}{pk}')
            fk = [f'FOREIGN KEY ("{names[f]}") REFERENCES "{o}" ("{c}")' for f, (o, c) in dict(keys or {}, id=("", "")).items() if f != "id"]
            con.execute(f'CREATE TABLE "{t}" ({", ".join(defs + fk)})')
            rows = frame[list(cols.values())].astype(object).where(frame[list(cols.values())].notna(), None).values.tolist()
            con.executemany(f'INSERT INTO "{t}" VALUES ({",".join("?" * len(cols))})', rows)
            froms[alias] = q(t)
            return t, names

        def spare(k, n):
            r = random.Random(f"{name}{k}")
            vals = dict(note=["", "", "", "gift", "call first"], status=["done", "done", "done"], source=["shop", "web", "phone"],
                        vat=[0.2], sku=None)[k]
            return [r.choice(vals) if vals else f"{r.randint(10**6, 10**7)}" for _ in range(n)]

        product_facts = [f for f in ("category", "supplier", "stock", "reorder", "cost") if f in d]
        order_facts = [f for f in ("when", "customer", "city", "country", "region", "staff", "payment") if f in d or f == "when"]
        line_facts = ["qty"] + ([] if total_only else ["price"]) + (["discount"] if "discount" in d else []) + (["total"] if has_total else [])
        col = lambda f: "when_text" if f == "when" else f
        pre = (lambda a: "") if shape == "flat" else (lambda a: a + ".")

        def know(alias, names, facts):
            for f in facts:
                at[f] = (alias, pre(alias) + q(names[f]))

        if shape == "flat":
            facts = ["order_id", "when", "product"] + product_facts + line_facts + order_facts[1:]
            if rng_flat:
                facts = facts[:2] + rng_flat.sample(facts[2:], len(facts) - 2)
            for s in spares[:2]:
                d[s] = spare(s, len(d))
            _, n = put("l", W["flat"], d, {f: col(f) for f in facts + spares[:2]})
            know("l", n, facts)
        else:
            prods = d.groupby("product", sort=False, as_index=False).first()[["product", "price"] + product_facts]
            prods = pd.concat([prods, extra_products(prods)], ignore_index=True)
            prods.insert(0, "id", range(1, len(prods) + 1))
            pid = dict(zip(prods["product"], prods.id))
            pcols = {"id": "id", "product": "product"} | {f: f for f in product_facts}
            pkeys = {"id": ("", "")}
            if shape == "full" and "category" in product_facts:
                cats = pd.DataFrame(dict(category=prods.category.unique()))
                cats.insert(0, "id", range(1, len(cats) + 1))
                t, n = put("k", W["categories"], cats, {"id": "id", "name": "category"}, {"id": ("", "")})
                know("k", {"category": n["name"]}, ["category"])
                prods["category_id"] = prods.category.map(dict(zip(cats.category, cats.id)))
                pcols = {"id": "id", "product": "product", "category_id": "category_id"} | {f: f for f in product_facts if f != "category"}
                pkeys["category_id"] = (t, n["id"])
                kid = n["id"]
            for s in [s for s in spares if s == "sku"]:
                prods[s] = spare(s, len(prods))
                pcols[s] = s
            if not total_only and list_price:
                pcols["list_price"] = "price"
            pt, pn = put("p", W["products"], prods, pcols, pkeys)
            know("p", pn, ["product"] + [f for f in product_facts if f in pcols])
            if "list_price" in pcols:
                at["list"] = ("p", "p." + q(pn["list_price"]))
            if "k" in froms:
                joins["k"] = ("p", f"p.{q(pn['category_id'])} = k.{q(kid)}")
            heads = d.groupby("order_id", sort=False, as_index=False).first()
            hcols = {"order_id": "order_id", "when": "when_text"}
            hkeys, cust, chosen = {}, [], [f for f in order_facts if f != "when"]
            if shape == "full" and "customer" in d:
                cust = ["customer"] + [f for f in ("city", "country", "region") if f in d]
                cs = heads.groupby("customer", sort=False, as_index=False).first()[cust]
                for f in cust[1:]:  # one address per customer, as the customers table says
                    d[f] = d.customer.map(dict(zip(cs.customer, cs[f])))
                cs.insert(0, "id", range(1, len(cs) + 1))
                t, n = put("c", W["customers"], cs, {"id": "id"} | {f: f for f in cust}, {"id": ("", "")})
                know("c", n, cust)
                heads["customer_id"] = heads.customer.map(dict(zip(cs.customer, cs.id)))
                hcols["customer_id"], hkeys["customer_id"] = "customer_id", (t, n["id"])
                cid = n["id"]
            if shape == "full" and "staff" in d:
                ss = pd.DataFrame(dict(staff=heads.staff.unique()))
                ss.insert(0, "id", range(1, len(ss) + 1))
                t, n = put("e", W["staffs"], ss, {"id": "id", "name": "staff"}, {"id": ("", "")})
                know("e", {"staff": n["name"]}, ["staff"])
                heads["staff_id"] = heads.staff.map(dict(zip(ss.staff, ss.id)))
                hcols["staff_id"], hkeys["staff_id"] = "staff_id", (t, n["id"])
                eid = n["id"]
            chosen = [f for f in chosen if f not in cust and not (f == "staff" and "e" in froms)]
            hcols |= {f: f for f in chosen}
            for s in [s for s in spares if s in ("note", "status", "source")][:1]:
                heads[s] = spare(s, len(heads))
                hcols[s] = s
            t, n = put("o", W["head"], heads, hcols, hkeys)
            know("o", n, ["order_id", "when"] + chosen)
            if "c" in froms:
                joins["c"] = ("o", f"o.{q(n['customer_id'])} = c.{q(cid)}")
            if "e" in froms:
                joins["e"] = ("o", f"o.{q(n['staff_id'])} = e.{q(eid)}")
            d["product_id"] = d["product"].map(pid)
            lt, ln = put("l", W["line"], d, {"order_id": "order_id", "product_id": "product_id"} | {f: f for f in line_facts},
                         {"order_id": (t, n["order_id"]), "product_id": (pt, pn["id"])})
            know("l", ln, line_facts)
            joins["o"] = ("l", f"l.{q(ln['order_id'])} = o.{q(n['order_id'])}")
            joins["p"] = ("l", f"l.{q(ln['product_id'])} = p.{q(pn['id'])}")
        con.commit()
        con.close()
        p = {f: at[f][1] for f in at}
        if has_total:
            at["revenue"] = at["total"]
        else:
            at["revenue"] = (at["qty"][0], f"{p['qty']} * {p['price']}" + (f" * (1 - {p['discount']})" if "discount" in at else ""))
            d["total"] = d.qty * d.price * (1 - d.discount if "discount" in d else 1)
        d["revenue"] = d["total"]
        w = at["when"]
        at["day"] = (w[0], f"date({w[1]})" if with_time else w[1])
        return Shop(name, str(path), d["when"].max().strftime("%Y-%m-%d"), at, froms, joins, "l",
                    products="p" if "p" in froms else "", frame=d)

    never = rng.random() < 0.6
    list_price = rng.random() < 0.4
    seed = rng.randint(0, 10**9)
    rng_flat = random.Random(seed) if rng.random() < 0.5 else None

    def extra_products(prods):
        """A shop's list usually holds a few things that never sold."""
        if not never:
            return prods.iloc[:0]
        e = prods.sample(min(4, len(prods)), random_state=seed % 1000).copy()
        e["product"] = [f"{p} {w}" for p, w in zip(e["product"], ["XL", "Mini", "Gift Set", "Refill"])]
        return e

    out.mkdir(parents=True, exist_ok=True)
    shop = write(d, out / f"{name}.sqlite")
    if rng_flat:
        rng_flat = random.Random(seed)
    twin = write(shake(d, seed), out / f"{name}.twin.sqlite")
    twin.today = shop.today
    return shop, twin


def shake(d, seed):
    """The same shop after a different few months: some orders gone, other amounts, other prices."""
    r = random.Random(seed)
    last = d[d["when"] == d["when"].max()].order_id.iloc[-1]
    gone = {o for o in d.order_id.unique() if r.random() < 0.35 and o != last}
    d = d[~d.order_id.isin(gone)].copy()
    d["qty"] = [max(1, x + r.choice([-2, -1, 0, 1, 2, 3])) for x in d.qty]
    if "price" in d:
        d["price"] = [round(x * r.uniform(0.8, 1.25), 2) for x in d.price]
    for f in ("stock", "cost"):
        if f in d:
            m = {p: (r.randint(0, 80) if f == "stock" else round(r.uniform(0.4, 0.8) * v, 2))
                 for p, v in d.groupby("product").price.first().items()}
            d[f] = d["product"].map(m)
    return d


# ---------------------------------------------------------------- shops never seen in training, in their own original shape

def original(name, frame, out=OUT):
    """vending, coffee and bread exactly as published, read by the app's own CSV reader, and a twin of each."""
    import csv
    from shop.load import to_sqlite
    made = []
    for twin in (False, True):
        d = shake(frame, 7) if twin else frame.copy()
        w = d["when"]
        if name == "vending":
            table = pd.DataFrame(dict(date=w.dt.strftime("%Y-%m-%d"), datetime=w.dt.strftime("%Y-%m-%d %H:%M:%S"), cash_type=d.payment,
                                      card=d.customer, money=d.price, coffee_name=d["product"]))
            d["qty"], at = 1, dict(order_id="rowid", when="datetime", day="date", payment="cash_type", price="money", revenue="money",
                                   product="coffee_name", qty="1")
        elif name == "coffee":
            table = pd.DataFrame(dict(transaction_id=d.order_id, transaction_date=w.dt.strftime("%Y-%m-%d"), transaction_time=w.dt.strftime("%H:%M:%S"),
                                      transaction_qty=d.qty, store_id=d.store.map({"Lower Manhattan": 5, "Hell's Kitchen": 8, "Astoria": 3}),
                                      store_location=d.store, product_id=d["product"].map(d.drop_duplicates("product").reset_index().set_index("product")["index"]),
                                      unit_price=d.price, product_category=d.category, product_type=d.kind, product_detail=d["product"]))
            at = dict(order_id="transaction_id", when="transaction_date", day="transaction_date", qty="transaction_qty", store="store_location",
                      price="unit_price", revenue="transaction_qty * unit_price", category="product_category", kind="product_type", product="product_detail")
        else:
            if twin:
                d = d.loc[d.index.repeat(d.qty.clip(upper=3))]
                d["qty"], w = 1, d["when"]
            table = pd.DataFrame(dict(Transaction=d.order_id, Item=d["product"], date_time=w.dt.strftime("%d-%m-%Y %H:%M"),
                                      period_day=pd.cut(w.dt.hour, [-1, 5, 11, 16, 20, 24], labels=["night", "morning", "afternoon", "evening", "night2"]).astype(str).str.replace("2", ""),
                                      weekday_weekend=(w.dt.weekday >= 5).map({True: "weekend", False: "weekday"})))
            at = dict(order_id='"Transaction"', when="date_time", day="date(date_time)", product="Item", qty="1")
        folder = out / "csv" / (name + (".twin" if twin else ""))
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / {"vending": "coffee_machine.csv", "coffee": "coffee_shop_sales.csv", "bread": "bread_basket.csv"}[name]
        table.to_csv(file, index=False, quoting=csv.QUOTE_MINIMAL)
        path = out / f"{name}{'.twin' if twin else ''}.sqlite"
        to_sqlite([file], path)
        if name != "bread":
            d["revenue"] = d.qty * d.price
        made.append(Shop(name, str(path), frame["when"].max().strftime("%Y-%m-%d"), {k: ("l", v) for k, v in at.items()}, {"l": file.stem},
                         unclear=["customer"] if name == "vending" else [], frame=d))
    return made


# ---------------------------------------------------------------- till exports: one table, one row for each thing sold

def export(name, frame, rng, out=OUT):
    """What many tills give out: no quantity (a row is one thing sold), often no order number, sometimes no price.

    Added after the practice shop (vending) showed that no training shop looked like this.
    """
    d = frame.copy()
    for f in ("supplier", "customer", "city", "region", "staff", "stock", "reorder", "cost", "discount"):
        if f in d and (f in ("stock", "reorder", "cost", "discount") or rng.random() < 0.5):
            d = d.drop(columns=f)
    d = d.dropna().drop_duplicates(["order_id", "product"])
    if "category" in d:
        d["category"] = d.groupby("product").category.transform("first")
    days = d["when"].dt.normalize()
    cut = days.min() + (days.max() - days.min()) * rng.uniform(0.55, 1.0)
    d = d[days <= cut.normalize()].tail(7000).reset_index(drop=True)
    if rng.random() < 0.6:
        pay = {o: rng.choice(["card", "card", "cash"]) for o in d.order_id.unique()}
        d["payment"] = d.order_id.map(pay)
    numbered, priced = rng.random() < 0.4, rng.random() < 0.75
    timed = d["when"].dt.strftime("%H:%M").nunique() > 5
    look = rng.choice(["one", "two", "both"]) if timed else "one"  # date with time, date and time apart, or a date and a full stamp
    S, W, seed = styler(rng), {k: rng.choice(v) for k, v in WORDS.items()}, rng.randint(0, 10**9)
    W["price"] = rng.choice(["price", "amount", "money", "total", "paid", "value"])
    order = ["when", "product", "category", "customer", "city", "country", "region", "staff", "payment"] + (["price"] if priced else [])
    order = [f for f in order if f in d]
    rng.shuffle(order)
    made = []
    for twin in (False, True):
        x = shake(d, seed) if twin else d.copy()
        x = x.loc[x.index.repeat(x.qty.clip(upper=3))].reset_index(drop=True)
        x["qty"] = 1
        if not numbered:
            x["order_id"] = range(1, len(x) + 1)
        at, cols = {"qty": "1", "order_id": "rowid"}, {}
        if numbered:
            cols[S(W["order_id"])] = x.order_id
            at["order_id"] = q(S(W["order_id"]))
        for f in order:
            n = S(W[f])
            if f == "when":
                date, stamp = x["when"].dt.strftime("%Y-%m-%d"), x["when"].dt.strftime("%Y-%m-%d %H:%M:%S")
                cols[n] = stamp if look == "one" and timed else date
                at["when"], at["day"] = q(n), f"date({q(n)})" if look == "one" and timed else q(n)
                if look != "one":
                    cols[S("time" if look == "two" else "full_time")] = x["when"].dt.strftime("%H:%M") if look == "two" else stamp
                    at["when"] = q(S("full_time")) if look == "both" else q(n)
            else:
                cols[n] = x[f]
                at[f] = q(n)
        if priced:
            at["revenue"], x["revenue"] = at["price"], x.price
        table = S(W["flat"])
        path = out / f"{name}{'.twin' if twin else ''}.sqlite"
        path.unlink(missing_ok=True)
        con = sqlite3.connect(path)
        pd.DataFrame(cols).to_sql(table, con, index=False)
        con.close()
        made.append(Shop(name, str(path), d["when"].max().strftime("%Y-%m-%d"), {k: ("l", v) for k, v in at.items()}, {"l": q(table)}, frame=x))
    return made
