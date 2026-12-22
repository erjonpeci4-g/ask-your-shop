"""The kinds of question a shop owner asks. Each kind gives wording, the answer worked out in pandas, and a query.

Three groups, so learning can be told apart from remembering:
  shown   the model is shown right queries for these in supervised training
  result  never shown a query; only told by the reward whether its result was right (GRPO)
  unseen  never used in training at all; only in the final test
"""
import random
from dataclasses import dataclass

import pandas as pd

from make.shops import Shop

T = pd.Timestamp
DIMS = dict(  # fact: (one, many)
    product=[("product", "products"), ("item", "items"), ("article", "articles")],
    category=[("category", "categories"), ("product category", "product categories"), ("type of product", "types of product")],
    supplier=[("supplier", "suppliers"), ("brand", "brands")], customer=[("customer", "customers"), ("client", "clients"), ("buyer", "buyers")],
    country=[("country", "countries")], city=[("city", "cities"), ("town", "towns")], region=[("region", "regions"), ("area", "areas")],
    staff=[("employee", "employees"), ("member of staff", "staff members"), ("salesperson", "salespeople")],
    store=[("shop", "shops"), ("location", "locations"), ("branch", "branches")], payment=[("payment method", "payment methods")],
    kind=[("type of product", "types of product")])
MONTHS = "January February March April May June July August September October November December".split()


@dataclass
class Ask:
    family: str
    texts: list          # wordings; the last ones are kept for tests
    sql: str
    rows: list           # worked out in pandas
    need: list


@dataclass
class Period:
    say: str             # " last month"
    sql: str             # condition on the day, with {d}
    a: pd.Timestamp = None
    b: pd.Timestamp = None

    def cut(self, f):
        if self.a is None:
            return f
        d = f["when"].dt.normalize()
        return f[(d >= self.a) & (d <= self.b)]


def periods(s: Shop):
    t = T(s.today)
    m0, y0 = t.replace(day=1), t.replace(month=1, day=1)
    out = dict(
        this_month=Period(" this month", f"{{d}} >= date('{s.today}', 'start of month')", m0, t),
        last_month=Period(" last month", f"{{d}} >= date('{s.today}', 'start of month', '-1 month') AND {{d}} < date('{s.today}', 'start of month')",
                          m0 - pd.DateOffset(months=1), m0 - pd.Timedelta(days=1)),
        this_year=Period(" this year", f"{{d}} >= date('{s.today}', 'start of year')", y0, t),
        last_year=Period(" last year", f"{{d}} >= date('{s.today}', 'start of year', '-1 year') AND {{d}} < date('{s.today}', 'start of year')",
                         y0 - pd.DateOffset(years=1), y0 - pd.Timedelta(days=1)),
        last_7=Period(" in the last 7 days", f"{{d}} > date('{s.today}', '-7 days')", t - pd.Timedelta(days=6), t),
        last_30=Period(" in the last 30 days", f"{{d}} > date('{s.today}', '-30 days')", t - pd.Timedelta(days=29), t),
        yesterday=Period(" yesterday", f"{{d}} = date('{s.today}', '-1 day')", t - pd.Timedelta(days=1), t - pd.Timedelta(days=1)),
        today=Period(" today", f"{{d}} = '{s.today}'", t, t),
        week=Period(" this week", f"{{d}} >= date('{s.today}', 'weekday 0', '-6 days')", t - pd.Timedelta(days=t.weekday()), t))
    return out


def random_period(s, r, all_time=0.3):
    if r.random() < all_time:
        return Period("", "")
    if r.random() < 0.5:
        return r.choice(list(periods(s).values()))
    d = s.frame["when"].dt.normalize()
    x = T(r.choice(d.unique().tolist()))
    kind = r.choice(["month", "month", "year", "quarter", "since", "between", "day"])
    if kind == "month":
        a = x.replace(day=1)
        say = r.choice([f" in {MONTHS[x.month - 1]} {x.year}", f" in {MONTHS[x.month - 1][:3]} {x.year}", f" during {MONTHS[x.month - 1]} {x.year}"])
        return Period(say, f"strftime('%Y-%m', {{d}}) = '{x:%Y-%m}'", a, a + pd.offsets.MonthEnd(0))
    if kind == "year":
        return Period(f" in {x.year}", f"strftime('%Y', {{d}}) = '{x.year}'", T(x.year, 1, 1), T(x.year, 12, 31))
    if kind == "quarter":
        k = (x.month - 1) // 3
        a = T(x.year, 3 * k + 1, 1)
        b = a + pd.offsets.QuarterEnd(0)
        return Period(r.choice([f" in Q{k + 1} {x.year}", f" in the {['first', 'second', 'third', 'fourth'][k]} quarter of {x.year}"]),
                      f"{{d}} BETWEEN '{a:%Y-%m-%d}' AND '{b:%Y-%m-%d}'", a, b)
    if kind == "since":
        return Period(f" since {x.day} {MONTHS[x.month - 1]} {x.year}", f"{{d}} >= '{x:%Y-%m-%d}'", x, T("2100-01-01"))
    if kind == "between":
        a = x.replace(day=1)
        b = a + pd.DateOffset(months=r.choice([1, 2, 3])) + pd.offsets.MonthEnd(0)
        return Period(f" from {MONTHS[a.month - 1]} {a.year} to {MONTHS[b.month - 1]} {b.year}",
                      f"{{d}} BETWEEN '{a:%Y-%m-%d}' AND '{b:%Y-%m-%d}'", a, b)
    return Period(f" on {x.day} {MONTHS[x.month - 1]} {x.year}", f"{{d}} = '{x:%Y-%m-%d}'", x, x)


# ---------------------------------------------------------------- measures

def measures(s, money=True):
    return (["revenue", "revenue"] if s.has("revenue") and money else []) + ["units", "orders"]


def m_sql(s, m):
    return dict(revenue=lambda: f"SUM({s.x('revenue')})", units=lambda: f"SUM({s.x('qty')})",
                orders=lambda: f"COUNT(DISTINCT {s.x('order_id')})")[m]()


def m_facts(m):
    return dict(revenue=["revenue"], units=["qty"], orders=["order_id"])[m]


def m_pd(m, g):
    """g: a frame or a groupby"""
    v = dict(revenue=lambda: g.revenue.sum(), units=lambda: g.qty.sum(), orders=lambda: g.order_id.nunique())[m]()
    return v


def select(s, cols, facts, where=(), tail=""):
    """SELECT cols FROM whatever holds the facts WHERE ..."""
    w = [x for x in where if x]
    return f"SELECT {', '.join(cols)} FROM {s.source(facts)}" + (f" WHERE {' AND '.join(w)}" if w else "") + (f" {tail}" if tail else "")


def when(s, p):
    return p.sql.format(d=s.x("day")) if p.sql else ""


def pf(p):
    return ["day"] if p.sql else []


def lit(v):
    return "'" + str(v).replace("'", "''") + "'"


def dims(s, *want):
    return [d for d in (want or ("product", "product", "product", "category", "supplier", "customer", "country", "city", "region", "staff",
                                 "store", "payment", "kind")) if s.has(d)]


def pairs(ser):
    return [(k, v.item() if hasattr(v, "item") else v) for k, v in ser.items()]


def num(v):
    v = v.item() if hasattr(v, "item") else v
    return round(v, 6) if isinstance(v, float) else v


def easy(name):
    """How a person would type a name from the data."""
    return name.title() if name.isupper() else name


def clear_top(ser, n):
    """No tie at the edge, so there is one right answer."""
    v = ser.sort_values(ascending=False)
    return len(v) > n and v.iloc[n - 1] > v.iloc[n] + 0.005


def fill(texts, **k):
    out = []
    for t in texts:
        x = t.format(**k)
        out.append(x[0].upper() + x[1:])
    return out


# ---------------------------------------------------------------- shown: queries are given in supervised training

def total(s, r):
    p, m = random_period(s, r, 0.15), r.choice(measures(s))
    f = p.cut(s.frame)
    texts = dict(
        revenue=["What were our sales{t}?", "How much money did we make{t}?", "Total revenue{t}?", "How much did we take{t}?", "What was our turnover{t}?",
                 "Give me the total sales{t}.", "How much did we sell for{t}?", "What did the shop bring in{t}?", "Our takings{t}, please?"],
        units=["How many items did we sell{t}?", "How many units were sold{t}?", "Number of items sold{t}?", "Total quantity sold{t}?", "How many pieces did we sell{t}?",
               "How many things did we sell{t}?", "Count of units sold{t}?"],
        orders=["How many orders did we have{t}?", "How many sales receipts were there{t}?", "Number of orders{t}?", "How many times did someone buy from us{t}?",
                "How many orders came in{t}?", "What was the number of orders{t}?"])[m]
    if len(f) < 2:
        return
    return Ask("total", fill(texts, t=p.say), select(s, [m_sql(s, m)], m_facts(m) + pf(p), [when(s, p)]), [(num(m_pd(m, f)),)], [0])


def _rank(s, r, low):
    p, d, m, n = random_period(s, r), r.choice(dims(s)), r.choice(measures(s)[:-1] if not low else ["units"]), r.choice([3, 5, 5, 10, 4, 7])
    one, many = r.choice(DIMS[d])
    v = m_pd(m, p.cut(s.frame).groupby(d))
    if not clear_top(-v if low else v, n):
        return
    top = v.sort_values(ascending=low).head(n)
    if low:
        texts = ["Which {n} {ds} sold the least{t}?", "What are our {n} worst-selling {ds}{t}?", "Bottom {n} {ds} by units sold{t}?", "Show the {n} {ds} with the fewest units sold{t}.",
                 "Name the {n} slowest-selling {ds}{t}.", "The {n} {ds} that sold worst{t}?"]
    elif m == "units":
        texts = ["What are our {n} best-selling {ds}{t}?", "Which {n} {ds} sold the most{t}?", "Top {n} {ds} by units sold{t}?", "Show me the {n} most popular {ds}{t}.",
                 "List the {n} {ds} with the most units sold{t}.", "What {n} {ds} did we sell most of{t}?", "The {n} {ds} that sold best{t}?"]
    else:
        texts = ["What are the top {n} {ds} by revenue{t}?", "Which {n} {ds} brought in the most money{t}?", "Top {n} {ds} by sales{t}?", "Show the {n} {ds} with the highest revenue{t}.",
                 "Which {n} {ds} earned us the most{t}?", "Our {n} biggest {ds} in money terms{t}?", "The {n} most valuable {ds} by sales{t}?"]
    if low and d == "customer" or (d in ("customer", "country", "city", "payment", "store", "staff", "region") and m == "units"):
        return
    sql = select(s, [s.x(d), m_sql(s, m)], [d] + m_facts(m) + pf(p), [when(s, p)], f"GROUP BY {s.x(d)} ORDER BY 2 {'ASC' if low else 'DESC'} LIMIT {n}")
    return Ask("bottom_n" if low else "top_n", fill(texts, n=n, ds=many, t=p.say), sql, pairs(top), [0])


def top_n(s, r):
    return _rank(s, r, False)


def bottom_n(s, r):
    return _rank(s, r, True)


def best_one(s, r):
    p, d, m = random_period(s, r), r.choice(dims(s)), r.choice(measures(s)[:-1])
    one, many = r.choice(DIMS[d])
    v = m_pd(m, p.cut(s.frame).groupby(d))
    if not clear_top(v, 1) or (m == "units" and d not in ("product", "category", "supplier", "kind")):
        return
    texts = (["Which {d} sold the most{t}?", "What is our best-selling {d}{t}?", "What was the most popular {d}{t}?", "Which {d} did we sell most of{t}?", "Our number one {d} by units{t}?"]
             if m == "units" else
             ["Which {d} brought in the most money{t}?", "Which {d} had the highest sales{t}?", "What was our top {d} by revenue{t}?", "Which {d} earned us the most{t}?",
              "Which {d} is worth the most to us in sales{t}?"])
    sql = select(s, [s.x(d), m_sql(s, m)], [d] + m_facts(m) + pf(p), [when(s, p)], f"GROUP BY {s.x(d)} ORDER BY 2 DESC LIMIT 1")
    return Ask("best_one", fill(texts, d=one, t=p.say), sql, pairs(v.sort_values(ascending=False).head(1)), [0])


def by_dim(s, r):
    p, d, m = random_period(s, r), r.choice(dims(s)), r.choice(measures(s))
    one, many = r.choice(DIMS[d])
    v = m_pd(m, p.cut(s.frame).groupby(d))
    if not 2 <= len(v) <= 60:
        return
    what = dict(revenue=r.choice(["sales", "revenue"]), units="units sold", orders="number of orders")[m]
    texts = ["Show {w} by {d}{t}.", "{w} per {d}{t}?", "Break down {w} by {d}{t}.", "What were the {w} for each {d}{t}?", "Give me {w} for every {d}{t}.", "Split the {w} up by {d}{t}."]
    sql = select(s, [s.x(d), m_sql(s, m)], [d] + m_facts(m) + pf(p), [when(s, p)], f"GROUP BY {s.x(d)} ORDER BY 2 DESC")
    return Ask("by_dim", fill(texts, d=one, w=what, t=p.say), sql, pairs(v), [0, 1])


def by_month(s, r):
    m = r.choice(measures(s))
    y = r.choice(sorted(s.frame["when"].dt.year.unique().tolist()))
    f = s.frame[s.frame["when"].dt.year == y]
    v = m_pd(m, f.groupby(f["when"].dt.strftime("%Y-%m")))
    if len(v) < 2:
        return
    what = dict(revenue=r.choice(["sales", "revenue"]), units="units sold", orders="number of orders")[m]
    texts = ["Show {w} by month in {y}.", "{w} per month in {y}?", "How did {w} go month by month in {y}?", "Monthly {w} for {y}?", "Give me {w} for each month of {y}.", "{w} in {y}, one line per month?"]
    k = f"strftime('%Y-%m', {s.x('day')})"
    sql = select(s, [f"{k} AS month", m_sql(s, m)], ["day"] + m_facts(m), [f"strftime('%Y', {s.x('day')}) = '{y}'"], f"GROUP BY {k} ORDER BY {k}")
    return Ask("by_month", fill(texts, w=what, y=y), sql, pairs(v), [1])


def count_distinct(s, r):
    p, d = random_period(s, r), r.choice(dims(s, "product", "customer", "customer", "country", "city", "supplier", "category"))
    f = p.cut(s.frame)
    if len(f) < 2:
        return
    one, many = r.choice(DIMS[d])
    texts = (["How many different {ds} bought from us{t}?", "How many {ds} did we have{t}?", "Number of {ds} who bought something{t}?", "How many unique {ds} were there{t}?", "How many separate {ds} ordered{t}?"]
             if d == "customer" else ["How many different {ds} did we sell to{t}?", "Number of {ds} we sold to{t}?", "How many {ds} did orders come from{t}?", "In how many {ds} did we have sales{t}?"]
             if d in ("country", "city") else ["How many different {ds} did we sell{t}?", "Number of different {ds} sold{t}?", "How many distinct {ds} were sold{t}?", "How many separate {ds} had at least one sale{t}?"])
    return Ask("count_distinct", fill(texts, ds=many, t=p.say), select(s, [f"COUNT(DISTINCT {s.x(d)})"], [d, "qty"] + pf(p), [when(s, p)]), [(int(f[d].nunique()),)], [0])


def avg_order(s, r):
    if not s.has("revenue"):
        return
    p = random_period(s, r)
    f = p.cut(s.frame)
    if len(f) < 2:
        return
    texts = ["What is the average order value{t}?", "How much does a customer spend per order on average{t}?", "Average amount per order{t}?", "What's a typical order worth on average{t}?",
             "What was the mean order total{t}?", "On average, how much is one order{t}?"]
    sql = select(s, [f"SUM({s.x('revenue')}) * 1.0 / COUNT(DISTINCT {s.x('order_id')})"], ["revenue", "order_id"] + pf(p), [when(s, p)])
    return Ask("avg_order", fill(texts, t=p.say), sql, [(num(f.revenue.sum() / f.order_id.nunique()),)], [0])


def one_value(s, r):
    p, d, m = random_period(s, r, 0.5), r.choice(dims(s)), r.choice(measures(s))
    f = p.cut(s.frame)
    if f.empty:
        return
    v = r.choice(f[d].dropna().unique().tolist())
    g = f[f[d] == v]
    if len(g) < 2 and r.random() < 0.7:
        return
    e = easy(v)
    if d in ("product", "category", "supplier", "kind"):
        texts = dict(units=["How many {v} did we sell{t}?", "How many units of {v} were sold{t}?", "Units sold of {v}{t}?", "What quantity of {v} did we sell{t}?", "How much {v} did we shift, in units{t}?"],
                     revenue=["How much money did {v} bring in{t}?", "What were the sales of {v}{t}?", "Revenue from {v}{t}?", "How much did we earn from {v}{t}?", "What did we take on {v}{t}?"],
                     orders=["How many orders included {v}{t}?", "In how many orders was {v} bought{t}?", "Number of orders with {v}{t}?", "How many orders had {v} in them{t}?"])[m]
    else:
        by = dict(customer="from {v}", country="from {v}", city="from {v}", region="in {v}", staff="by {v}", store="at {v}", payment="paid by {v}")[d].format(v=e)
        texts = [x.replace("{by}", by) for x in dict(
            units=["How many items were sold {by}{t}?", "Units sold {by}{t}?", "Number of items sold {by}{t}?"],
            revenue=["What were the sales {by}{t}?", "How much revenue came {by}{t}?", "Total sales {by}{t}?", "How much money came {by}{t}?"],
            orders=["How many orders were there {by}{t}?", "Number of orders {by}{t}?", "Count the orders {by}{t}."])[m]]
        if m == "units":
            texts = [x.replace("sold from", "sold to") for x in texts]
        texts = [x.replace("came by", "was made by").replace("came at", "was made at").replace("came in ", "was made in ").replace("came paid", "was paid").replace("{", "{") for x in texts]
    sql = select(s, [m_sql(s, m)], [d] + m_facts(m) + pf(p), [f"{s.x(d)} = {lit(v)}", when(s, p)])
    return Ask("one_value", [x.replace("{v}", e).replace("{t}", p.say) for x in texts], sql, [(num(m_pd(m, g)),)], [0])


def _two(s, r):
    """Two periods to compare, the later one first."""
    P = periods(s)
    a, b = r.choice([("this_month", "last_month"), ("this_month", "last_month"), ("this_year", "last_year")])
    return P[a], P[b]


def _cases(s, m, a, b):
    val = s.x("revenue") if m == "revenue" else s.x("qty")
    f = lambda p: f"SUM(CASE WHEN {when(s, p)} THEN {val} ELSE 0 END)"
    return f(a), f(b)


def compare_drop(s, r):
    a, b = _two(s, r)
    d, m = r.choice(dims(s, "product", "product", "category", "supplier", "country", "city", "region", "kind")), r.choice(measures(s)[:-1])
    if d in ("country", "city", "region") and m == "units":
        return
    va, vb = m_pd(m, a.cut(s.frame).groupby(d)), m_pd(m, b.cut(s.frame).groupby(d))
    idx = s.frame[d].dropna().unique()
    va, vb = va.reindex(idx).fillna(0), vb.reindex(idx).fillna(0)
    if vb.sum() == 0:
        return
    down = r.random() < 0.7
    hit = idx[((va < vb - 0.005) if down else (va > vb + 0.005)).values]
    if not 1 <= len(hit) <= 400:
        return
    one, many = r.choice(DIMS[d])
    A, B = a.say.strip(), b.say.strip()
    if m == "units":
        texts = ["Which {ds} sold {less} {A} than {B}?", "Which {ds} are selling {less} {A} compared to {B}?", "List the {ds} that sold {less} {A} than {B}.", "What {ds} went {dn} in units sold from {B} to {A}?",
                 "Which {ds} have {fewer} units sold {A} than {B}?"]
    else:
        texts = ["Which {ds} made {less} money {A} than {B}?", "Which {ds} have {lower} sales {A} than {B}?", "Which {ds} went {dn} in revenue {A} compared to {B}?", "Show {ds} whose sales are {lower} {A} than {B}.",
                 "What {ds} earned {less} {A} than {B}?"]
    w = dict(less="less", lower="lower", dn="down", fewer="fewer") if down else dict(less="more", lower="higher", dn="up", fewer="more")
    sa, sb = _cases(s, m, a, b)
    op = "<" if down else ">"
    sql = select(s, [s.x(d), f"{sa} AS now", f"{sb} AS earlier"], [d, "day"] + m_facts(m), [], f"GROUP BY {s.x(d)} HAVING now {op} earlier")
    va, vb = dict(zip(idx, va)), dict(zip(idx, vb))
    return Ask("compare_drop", fill(texts, ds=many, A=A, B=B, **w), sql, [(k, num(va[k]), num(vb[k])) for k in hit], [0])


def threshold(s, r):
    if not s.has("revenue"):
        return
    p, d = random_period(s, r), r.choice(dims(s, "customer", "customer", "product", "country", "city", "staff"))
    v = p.cut(s.frame).groupby(d).revenue.sum()
    if len(v) < 4:
        return
    x = v.quantile(r.uniform(0.6, 0.95))
    x = next((k for k in (10, 20, 25, 50, 75, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 20000, 50000, 100000) if k >= x), None)
    hit = v[v > x] if x else []
    if not 1 <= len(hit) <= 200:
        return
    one, many = r.choice(DIMS[d])
    texts = (["Which {ds} spent more than {x}{t}?", "List {ds} who spent over {x}{t}.", "Who spent more than {x} with us{t}?", "Show me every {d} with total spending above {x}{t}.", "Which {ds} are over {x} in total spend{t}?"] if d == "customer" else
             ["Which {ds} had sales of more than {x}{t}?", "List {ds} with over {x} in sales{t}.", "Which {ds} made more than {x}{t}?", "Show every {d} with revenue above {x}{t}.", "What {ds} passed {x} in sales{t}?"])
    sql = select(s, [s.x(d), m_sql(s, "revenue")], [d, "revenue"] + pf(p), [when(s, p)], f"GROUP BY {s.x(d)} HAVING {m_sql(s, 'revenue')} > {x}")
    return Ask("threshold", fill(texts, ds=many, d=one, x=x, t=p.say), sql, pairs(hit), [0])


DAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


def best_day(s, r):
    p, m = random_period(s, r, 0.6), r.choice(measures(s))
    f = p.cut(s.frame)
    v = m_pd(m, f.groupby((f["when"].dt.weekday + 1) % 7))
    low = r.random() < 0.3
    if len(v) < 5 or not clear_top(-v if low else v, 1):
        return
    w = dict(revenue="sales", units="units sold", orders="orders")[m]
    texts = (["Which day of the week has the {hi} {w}{t}?", "What weekday is {best} for {w}{t}?", "On which day of the week do we get the {hi} {w}{t}?", "Our {best} weekday by {w}{t}?"])
    hi, best = ("lowest" if m == "revenue" else "fewest", "worst") if low else ("highest" if m == "revenue" else "most", "best")
    k = f"strftime('%w', {s.x('day')})"
    case = f"CASE {k} " + " ".join(f"WHEN '{i}' THEN '{n}'" for i, n in enumerate(DAYS)) + " END"
    sql = select(s, [f"{case} AS weekday", m_sql(s, m)], ["day"] + m_facts(m), [when(s, p)], f"GROUP BY {k} ORDER BY 2 {'ASC' if low else 'DESC'} LIMIT 1")
    k0, v0 = pairs(v.sort_values(ascending=low).head(1))[0]
    return Ask("best_day", fill(texts, w=w, hi=hi, best=best, t=p.say), sql, [(DAYS[k0], v0)], [0])


def last_sale(s, r):
    d = r.choice(dims(s, "product", "product", "customer"))
    v = r.choice(s.frame[d].dropna().unique().tolist())
    first = r.random() < 0.25
    w = s.frame[s.frame[d] == v]["when"]
    day = (w.min() if first else w.max()).strftime("%Y-%m-%d")
    e = easy(v)
    L = "first" if first else "last"
    texts = ([f"When did we {L} sell {e}?", f"When was {e} {L} sold?", f"Date of the {L} sale of {e}?", f"What day was {e} sold for the {L} time?"] if d == "product" else
             [f"When did {e} {L} buy from us?", f"When was the {L} order from {e}?", f"Date of {e}'s {L} order?", f"On what day did {e} {L} order?"])
    sql = select(s, [f"{'MIN' if first else 'MAX'}({s.x('day')})"], [d, "day"], [f"{s.x(d)} = {lit(v)}"])
    return Ask("last_sale", texts, sql, [(day,)], [0])


def low_stock(s, r):
    if not s.has("stock"):
        return
    listed = s.frame.groupby("product", as_index=False).first()
    f = s.source(["product", "stock"])
    if s.products and len(s.froms) > 1:  # the products table may list things that never sold
        import sqlite3
        c = sqlite3.connect(s.path)
        cols = ["product", "stock"] + (["reorder"] if s.has("reorder") else [])
        listed = pd.DataFrame(c.execute(f"SELECT {', '.join(s.x(x) for x in cols)} FROM {f}").fetchall(), columns=cols)
    if s.has("reorder") and r.random() < 0.6:
        hit = listed[listed.stock < listed.reorder]
        texts = ["Which products are below their reorder level?", "What do we need to reorder?", "Which items have less stock than their reorder level?", "What stock is under the reorder point?", "Which products should be reordered now?"]
        cond, facts = f"{s.x('stock')} < {s.x('reorder')}", ["product", "stock", "reorder"]
    else:
        x = r.choice([5, 10, 15, 20, 25, 50])
        hit = listed[listed.stock < x]
        texts = [f"Which products have fewer than {x} in stock?", f"What is running low, under {x} left?", f"List items with stock below {x}.", f"Which articles have less than {x} units left in stock?", f"What do we have fewer than {x} of on the shelf?"]
        cond, facts = f"{s.x('stock')} < {x}", ["product", "stock"]
    if not 1 <= len(hit) <= 200:
        return
    return Ask("low_stock", texts, select(s, [f"DISTINCT {s.x('product')}", s.x("stock")], facts, [cond]), [(a, int(b)) for a, b in zip(hit["product"], hit.stock)], [0])


# ---------------------------------------------------------------- result: only the reward tells the model if it was right

def not_sold(s, r):
    n = r.choice([14, 30, 60, 90])
    f = s.frame
    d = r.choice(dims(s, "product", "product", "customer"))
    last = f.groupby(d)["when"].max().dt.normalize()
    names = set(last[last <= T(s.today) - pd.Timedelta(days=n)].index)
    if not 1 <= len(names) <= 300:
        return
    one, many = r.choice(DIMS[d])
    texts = (["Which {ds} have sold before but not in the last {n} days?", "Which {ds} have had no sales in the last {n} days, though they sold earlier?", "Which {ds} last sold more than {n} days ago?", "What {ds} did we use to sell but haven't sold in the last {n} days?"] if d == "product" else
             ["Which {ds} haven't bought anything in the last {n} days?", "Which {ds} last ordered more than {n} days ago?", "Who has not bought from us in the last {n} days?", "What {ds} have we not seen in the last {n} days?"])
    sql = select(s, [s.x(d), f"MAX({s.x('day')})"], [d, "day"] + (["qty"] if d == "product" else []), [], f"GROUP BY {s.x(d)} HAVING MAX({s.x('day')}) <= date('{s.today}', '-{n} days')")
    return Ask("not_sold", fill(texts, ds=many, n=n), sql, [(k, last[k].strftime("%Y-%m-%d")) for k in names], [0])


def share(s, r):
    p, d = random_period(s, r, 0.5), r.choice(dims(s, "category", "category", "country", "product", "city", "staff", "supplier", "payment", "store"))
    m = "revenue" if s.has("revenue") else "units"
    f = p.cut(s.frame)
    if f.empty or f[d].nunique() < 2:
        return
    v = r.choice(f[d].value_counts().index[:8].tolist())
    x = 100 * m_pd(m, f[f[d] == v]) / m_pd(m, f)
    w = "sales" if m == "revenue" else "units sold"
    texts = ["What percentage of {w} came from {v}{t}?", "What share of our {w} is {v}{t}, in percent?", "How big a part of {w} is {v}{t}, as a percentage?", "{v} makes up what percent of {w}{t}?"]
    val = s.x("revenue") if m == "revenue" else s.x("qty")
    sql = select(s, [f"100.0 * SUM(CASE WHEN {s.x(d)} = {lit(v)} THEN {val} ELSE 0 END) / SUM({val})"], [d] + m_facts(m) + pf(p), [when(s, p)])
    return Ask("share", fill(texts, w=w, v=easy(v).replace("{", "").replace("}", ""), t=p.say), sql, [(num(x),)], [0])


def repeat_customers(s, r):
    if not s.has("customer"):
        return
    p, n = random_period(s, r, 0.5), r.choice([2, 2, 3, 5])
    v = p.cut(s.frame).groupby("customer").order_id.nunique()
    v = v[v >= n]
    if len(v) < 1:
        return
    times = {2: "more than once", 3: "at least 3 times", 5: "at least 5 times"}[n]
    texts = ["How many customers bought {x}{t}?", "How many customers ordered {x}{t}?", "Number of customers with orders placed {x}{t}?", "Count the clients who came back and bought {x}{t}."]
    inner = select(s, [s.x("customer")], ["customer", "order_id"] + pf(p), [when(s, p)], f"GROUP BY {s.x('customer')} HAVING COUNT(DISTINCT {s.x('order_id')}) >= {n}")
    return Ask("repeat_customers", fill(texts, x=times, t=p.say), f"SELECT COUNT(*) FROM ({inner})", [(len(v),)], [0])


def change(s, r):
    a, b = _two(s, r)
    m = r.choice(measures(s))
    if m == "orders":
        m = "units"
    x, y = m_pd(m, a.cut(s.frame)), m_pd(m, b.cut(s.frame))
    if y == 0 or x == y:
        return
    w = "sales" if m == "revenue" else "units sold"
    texts = ["What is the difference in {w} between {A} and {B}?", "By how much did {w} change {A} compared to {B}?", "How much higher or lower are {w} {A} than {B}?", "{w} {A} minus {B}: what is the difference?"]
    sa, sb = _cases(s, m, a, b)
    return Ask("change", fill(texts, w=w, A=a.say.strip(), B=b.say.strip()), select(s, [f"{sa} - {sb}"], ["day"] + m_facts(m)), [(num(x - y),)], [0])


def items_per_order(s, r):
    p = random_period(s, r)
    f = p.cut(s.frame)
    if len(f) < 3:
        return
    texts = ["How many items are in an order on average{t}?", "Average number of items per order{t}?", "How many units does a typical order hold on average{t}?", "On average, how many pieces are bought per order{t}?"]
    return Ask("items_per_order", fill(texts, t=p.say), select(s, [f"SUM({s.x('qty')}) * 1.0 / COUNT(DISTINCT {s.x('order_id')})"], ["qty", "order_id"] + pf(p), [when(s, p)]), [(num(f.qty.sum() / f.order_id.nunique()),)], [0])


def busiest_date(s, r):
    p, m = random_period(s, r, 0.5), r.choice(measures(s))
    f = p.cut(s.frame)
    v = m_pd(m, f.groupby(f["when"].dt.strftime("%Y-%m-%d")))
    if not clear_top(v, 1):
        return
    w = dict(revenue="sales", units="units sold", orders="orders")[m]
    texts = ["On which date did we have the {hi} {w}{t}?", "What was our best single day for {w}{t}?", "Which date had the {hi} {w}{t}?", "What was the record day for {w}{t}?"]
    sql = select(s, [f"{s.x('day')}", m_sql(s, m)], ["day"] + m_facts(m), [when(s, p)], f"GROUP BY {s.x('day')} ORDER BY 2 DESC LIMIT 1")
    return Ask("busiest_date", fill(texts, w=w, hi="highest" if m == "revenue" else "most", t=p.say), sql, pairs(v.sort_values(ascending=False).head(1)), [0])


def top_within(s, r):
    p, d = random_period(s, r, 0.5), r.choice(dims(s, "category", "country", "customer", "city", "staff", "store", "supplier", "region") or ["product"])
    if d == "product":
        return
    f = p.cut(s.frame)
    if f.empty:
        return
    x, n, m = r.choice(f[d].dropna().unique().tolist()), r.choice([1, 3, 5]), r.choice(measures(s)[:-1])
    v = m_pd(m, f[f[d] == x].groupby("product"))
    if not clear_top(v, n):
        return
    where = dict(category="in {x}", country="in {x}", customer="for {x}", city="in {x}", staff="by {x}", store="at {x}", supplier="from {x}", region="in {x}")[d].format(x=easy(x))
    k = "product" if n == 1 else f"{n} products"
    texts = (["What {isare} the best-selling {k} {wh}{t}?", "Which {k} sold the most units {wh}{t}?", "Top {k} by units sold {wh}{t}?", "The most popular {k} {wh}{t}?"] if m == "units" else
             ["What {isare} the top {k} by revenue {wh}{t}?", "Which {k} made the most money {wh}{t}?", "Top {k} by sales {wh}{t}?", "The {k} with the highest revenue {wh}{t}?"])
    sql = select(s, [s.x("product"), m_sql(s, m)], [d, "product"] + m_facts(m) + pf(p), [f"{s.x(d)} = {lit(x)}", when(s, p)], f"GROUP BY {s.x('product')} ORDER BY 2 DESC LIMIT {n}")
    return Ask("top_within", fill(texts, isare="is" if n == 1 else "are", k=k, wh=where.replace("{", "").replace("}", ""), t=p.say), sql, pairs(v.sort_values(ascending=False).head(n)), [0])


# ---------------------------------------------------------------- unseen: only in the final test

def top_per_group(s, r):
    d = r.choice(dims(s, "category", "country", "staff", "store", "city", "region", "supplier") or [None])
    m = r.choice(measures(s)[:-1])
    if not d:
        return
    p = random_period(s, r, 0.6)
    v = m_pd(m, p.cut(s.frame).groupby([d, "product"])).reset_index(name="v")
    rows = []
    for k, g in v.groupby(d):
        g = g.sort_values("v", ascending=False)
        if len(g) > 1 and g.v.iloc[0] <= g.v.iloc[1] + 0.005:
            return
        rows.append((k, g["product"].iloc[0], num(g.v.iloc[0])))
    if not 2 <= len(rows) <= 60:
        return
    one, _ = DIMS[d][0]
    texts = (["What is the best-selling product in each {d}{t}?", "For every {d}, which product sold the most units{t}?", "Best seller per {d}{t}?"] if m == "units" else
             ["Which product made the most money in each {d}{t}?", "For every {d}, which product had the highest revenue{t}?", "Top product by sales per {d}{t}?"])
    if d == "staff":
        texts = [x.replace("in each", "for each") for x in texts]
    inner = select(s, [f"{s.x(d)} AS g", f"{s.x('product')} AS p", f"{m_sql(s, m)} AS v", f"ROW_NUMBER() OVER (PARTITION BY {s.x(d)} ORDER BY {m_sql(s, m)} DESC) AS n"],
                   [d, "product"] + m_facts(m) + pf(p), [when(s, p)], f"GROUP BY {s.x(d)}, {s.x('product')}")
    return Ask("top_per_group", fill(texts, d=one, t=p.say), f"SELECT g, p, v FROM ({inner}) WHERE n = 1", rows, [0, 1])


def bought_together(s, r):
    f = s.frame
    x = r.choice(f["product"].value_counts().index[:15].tolist())
    with_x = f[f.order_id.isin(f[f["product"] == x].order_id) & (f["product"] != x)]
    v = with_x.groupby("product").order_id.nunique()
    n = r.choice([1, 3, 5])
    if len(v) < 2 or not clear_top(v, n):
        return
    k = "product is" if n == 1 else f"{n} products are"
    texts = [f"Which {k} most often bought together with {easy(x)}?", f"Which {k} most often in the same order as {easy(x)}?", f"When people buy {easy(x)}, which {'other product do' if n == 1 else f'{n} other products do'} they most often buy in the same order?"]
    inner = select(s, [s.x("order_id")], ["order_id", "product", "qty"], [f"{s.x('product')} = {lit(x)}"])
    sql = select(s, [s.x("product"), m_sql(s, "orders")], ["product", "order_id", "qty"], [f"{s.x('order_id')} IN ({inner})", f"{s.x('product')} <> {lit(x)}"], f"GROUP BY {s.x('product')} ORDER BY 2 DESC LIMIT {n}")
    return Ask("bought_together", texts, sql, pairs(v.sort_values(ascending=False).head(n)), [0])


def new_customers(s, r):
    if not s.has("customer"):
        return
    p = random_period(s, r, 0)
    first = s.frame.groupby("customer")["when"].min().dt.normalize()
    v = first[(first >= p.a) & (first <= p.b)]
    if len(v) < 1:
        return
    texts = ["How many new customers did we get{t}?", "How many customers bought from us for the first time{t}?", "Number of first-time customers{t}?"]
    inner = select(s, [f"MIN({s.x('day')}) AS f"], ["customer", "day"], [], f"GROUP BY {s.x('customer')}")
    return Ask("new_customers", fill(texts, t=p.say), f"SELECT COUNT(*) FROM ({inner}) WHERE {p.sql.format(d='f')}", [(len(v),)], [0])


def pct_change(s, r):
    a, b = _two(s, r)
    m = r.choice(measures(s)[:-1])
    x, y = m_pd(m, a.cut(s.frame)), m_pd(m, b.cut(s.frame))
    if y == 0 or x == y:
        return
    w = "sales" if m == "revenue" else "units sold"
    texts = ["By what percentage did {w} change {A} compared to {B}?", "How many percent are {w} up or down {A} versus {B}?", "What is the percent change in {w} from {B} to {A}?"]
    sa, sb = _cases(s, m, a, b)
    return Ask("pct_change", fill(texts, w=w, A=a.say.strip(), B=b.say.strip()), select(s, [f"100.0 * ({sa} - {sb}) / {sb}"], ["day"] + m_facts(m)), [(num(100 * (x - y) / y),)], [0])


def above_average(s, r):
    d = r.choice(dims(s, "product", "customer", "category", "country", "city", "staff"))
    m = "revenue" if s.has("revenue") else "units"
    p = random_period(s, r, 0.6)
    v = m_pd(m, p.cut(s.frame).groupby(d))
    hit = v[v > v.mean() + 0.005]
    if len(v) < 4 or not 1 <= len(hit) <= 150 or ((v - v.mean()).abs() < 0.01).any():
        return
    one, many = DIMS[d][0]
    w = "sales" if m == "revenue" else "units sold"
    texts = ["Which {ds} have {w} above the average {d}{t}?", "List the {ds} with higher total {w} than the average {d}{t}.", "Which {ds} did better than average in {w}{t}?"]
    inner = select(s, [f"{s.x(d)} AS g", f"{m_sql(s, m)} AS v"], [d] + m_facts(m) + pf(p), [when(s, p)], f"GROUP BY {s.x(d)}")
    return Ask("above_average", fill(texts, ds=many, d=one, w=w, t=p.say), f"WITH t AS ({inner}) SELECT g, v FROM t WHERE v > (SELECT AVG(v) FROM t)", pairs(hit), [0])


def days_above(s, r):
    p, m = random_period(s, r, 0.4), r.choice(measures(s))
    f = p.cut(s.frame)
    v = m_pd(m, f.groupby(f["when"].dt.strftime("%Y-%m-%d")))
    if len(v) < 5:
        return
    x = v.quantile(r.uniform(0.3, 0.8))
    x = max(1, round(x, -(len(str(int(x))) - 1)))
    n = int((v > x).sum())
    if not 1 <= n < len(v):
        return
    x = int(x)
    w = dict(revenue=f"sales of more than {x}", units=f"more than {x} units sold", orders=f"more than {x} orders")[m]
    texts = ["On how many days did we have {w}{t}?", "How many days had {w}{t}?", "Count the days with {w}{t}."]
    inner = select(s, [s.x("day")], ["day"] + m_facts(m), [when(s, p)], f"GROUP BY {s.x('day')} HAVING {m_sql(s, m)} > {x}")
    return Ask("days_above", fill(texts, w=w, t=p.say), f"SELECT COUNT(*) FROM ({inner})", [(n,)], [0])


SHOWN = [total, top_n, bottom_n, best_one, by_dim, by_month, count_distinct, avg_order, one_value, one_value, compare_drop, compare_drop,
         threshold, best_day, last_sale, low_stock]
RESULT = [not_sold, share, repeat_customers, change, items_per_order, busiest_date, top_within]
UNSEEN = [top_per_group, bought_together, new_customers, pct_change, above_average, days_above]


# ---------------------------------------------------------------- questions the data can't answer

def cannot(s, r, test=False):
    """(question, reason). The missing-fact kind asks something fair that this shop just doesn't record."""
    t = random_period(s, r, 0.4).say
    x = easy(r.choice(s.frame["product"].unique().tolist()))
    gone = [d for d in ("category", "supplier", "customer", "country", "city", "staff", "store", "payment") if not s.has(d) and d not in s.unclear
            and not (d in ("country", "city") and s.has("region")) and not (d == "category" and s.has("kind"))]
    kind = r.random()
    if kind < 0.45 and gone:
        d = r.choice(gone)
        one, many = r.choice(DIMS[d])
        say = [f"Which {one} brought in the most sales{t}?", f"Show sales by {one}{t}.", f"What are our top 5 {many}{t}?", f"How many different {many} are in our sales{t}?", f"Which {many} sold less this month than last month?"]
        return r.choice(say[3:] if test else say[:4]), f"the data doesn't record the {one}"
    if kind < 0.65 and not (s.has("cost") and s.has("stock")):
        if not s.has("cost") and (s.has("stock") or r.random() < 0.6):
            say = [f"What was our profit{t}?", f"Which products have the best profit margin{t}?", f"How much profit did {x} make{t}?", f"Which products do we make the most profit on{t}?"]
            return r.choice(say[2:] if test else say[:3]), "the data doesn't record what products cost to buy"
        say = [f"How many {x} do we have in stock?", "Which products are running low in stock?", "What do we need to reorder?", "How much stock is left on the shelf?"]
        if not s.has("stock"):
            return r.choice(say[2:] if test else say[:3]), "the data doesn't record stock"
    other = [("Why did sales go down{t}?", "the data shows what was sold, not why"), ("Why is {x} not selling?", "the data shows what was sold, not why"),
             ("How much will we sell next month?", "the data only covers the past"), ("What will be our best seller next year?", "the data only covers the past"),
             ("Did the weather affect our sales{t}?", "the data doesn't record the weather"), ("How old are our customers?", "the data doesn't record customers' ages"),
             ("What do customers think of {x}?", "the data doesn't record reviews"), ("How much did we spend on advertising{t}?", "the data doesn't record advertising"),
             ("What are our competitors charging for {x}?", "the data doesn't record competitors' prices"), ("Delete all the orders{t}.", "I only read the data, I don't change it"),
             ("Change the price of {x} to 10.", "I only read the data, I don't change it"), ("How many people visited the shop{t}?", "the data only records sales, not visits")]
    held = [("How much rent did we pay{t}?", "the data doesn't record rent"), ("How long did deliveries take on average{t}?", "the data doesn't record delivery times"),
            ("How many hours did the staff work{t}?", "the data doesn't record working hours"), ("How many people left without buying anything{t}?", "the data only records sales"),
            ("Should I open a second shop?", "that is a decision the data can't make"), ("How many website clicks did we get{t}?", "the data doesn't record website visits"),
            ("Remove {x} from the list.", "I only read the data, I don't change it"), ("Which products got the most complaints{t}?", "the data doesn't record complaints"),
            ("What tax do I owe{t}?", "the data doesn't hold the tax rules"), ("Will {x} sell out next week?", "the data only covers the past")]
    a, b = r.choice(held if test else other)
    return a.format(t=t, x=x), b
