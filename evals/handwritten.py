"""Test questions written by hand (by Claude, not by shop owners), before any model was run on them.

They use everyday, sometimes sloppy wording about three shops never seen in training, and many ask for things no template
covers. python -m evals.handwritten  ->  data/questions/test_hand.json
"""
import json
from pathlib import Path

from shop.guard import connect, run

C = "coffee_shop_sales"
REV = "transaction_qty * unit_price"
B = "bread_basket"
RF = "rental r JOIN inventory i ON r.inventory_id = i.inventory_id JOIN film f ON i.film_id = f.film_id"
WD = "CASE strftime('%w', {d}) WHEN '0' THEN 'Sunday' WHEN '1' THEN 'Monday' WHEN '2' THEN 'Tuesday' WHEN '3' THEN 'Wednesday' WHEN '4' THEN 'Thursday' WHEN '5' THEN 'Friday' ELSE 'Saturday' END"
JUN, MAY = "transaction_date >= '2023-06-01'", "transaction_date BETWEEN '2023-05-01' AND '2023-05-31'"

# (question, query or None when the data can't answer it, columns that must be shown)
COFFEE = [
    ("so how much money came in last month", f"SELECT SUM({REV}) FROM {C} WHERE {MAY}", [0]),
    ("Which products sold less than last month?", f"SELECT product_detail FROM {C} GROUP BY 1 HAVING SUM(CASE WHEN {JUN} THEN transaction_qty ELSE 0 END) < SUM(CASE WHEN {MAY} THEN transaction_qty ELSE 0 END)", [0]),
    ("whats our busiest hour of the day?", f"SELECT CAST(substr(transaction_time, 1, 2) AS INTEGER), COUNT(*) FROM {C} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("How many cups of Earl Grey Rg went over the counter in March?", f"SELECT SUM(transaction_qty) FROM {C} WHERE product_detail = 'Earl Grey Rg' AND transaction_date LIKE '2023-03%'", [0]),
    ("Which of our three shops makes the most money?", f"SELECT store_location, SUM({REV}) FROM {C} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("compare sales of the shops", f"SELECT store_location, SUM({REV}) FROM {C} GROUP BY 1", [0, 1]),
    ("What did Astoria make in June?", f"SELECT SUM({REV}) FROM {C} WHERE store_location = 'Astoria' AND {JUN}", [0]),
    ("What's the most expensive thing we sell?", f"SELECT product_detail, unit_price FROM {C} ORDER BY unit_price DESC LIMIT 1", [0]),
    ("How many different things are on our menu?", f"SELECT COUNT(DISTINCT product_detail) FROM {C}", [0]),
    ("is bakery doing better or worse than last month, by how much money", f"SELECT SUM(CASE WHEN {JUN} THEN {REV} ELSE 0 END) - SUM(CASE WHEN {MAY} THEN {REV} ELSE 0 END) FROM {C} WHERE product_category = 'Bakery'", [0]),
    ("Best month so far this year for revenue?", f"SELECT strftime('%Y-%m', transaction_date), SUM({REV}) FROM {C} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [1]),
    ("Which 3 pastries or other bakery items sell best?", f"SELECT product_detail, SUM(transaction_qty) FROM {C} WHERE product_category = 'Bakery' GROUP BY 1 ORDER BY 2 DESC LIMIT 3", [0]),
    ("How much tea do we sell compared to coffee, in units?", f"SELECT product_category, SUM(transaction_qty) FROM {C} WHERE product_category IN ('Tea', 'Coffee') GROUP BY 1", [1]),
    ("What part of our money comes from coffee, in percent?", f"SELECT 100.0 * SUM(CASE WHEN product_category = 'Coffee' THEN {REV} ELSE 0 END) / SUM({REV}) FROM {C}", [0]),
    ("how much do we take on an average day", f"SELECT SUM({REV}) / COUNT(DISTINCT transaction_date) FROM {C}", [0]),
    ("What was our worst day ever in terms of money?", f"SELECT transaction_date, SUM({REV}) FROM {C} GROUP BY 1 ORDER BY 2 LIMIT 1", [0]),
    ("How many sales were made before 8 in the morning?", f"SELECT COUNT(DISTINCT transaction_id) FROM {C} WHERE transaction_time < '08:00:00'", [0]),
    ("Do we sell more on weekends or on weekdays? Give me revenue for both.", f"SELECT CASE WHEN strftime('%w', transaction_date) IN ('0', '6') THEN 'weekend' ELSE 'weekday' END, SUM({REV}) FROM {C} GROUP BY 1", [1]),
    ("Show me takings for each day of the last week, the last 7 days I mean", f"SELECT transaction_date, SUM({REV}) FROM {C} WHERE transaction_date > date('2023-06-30', '-7 days') GROUP BY 1", [0, 1]),
    ("Which category earns the least?", f"SELECT product_category, SUM({REV}) FROM {C} GROUP BY 1 ORDER BY 2 LIMIT 1", [0]),
    ("average amount of a sale at Hell's Kitchen?", f"SELECT SUM({REV}) / COUNT(DISTINCT transaction_id) FROM {C} WHERE store_location = 'Hell''s Kitchen'", [0]),
    ("How many Chocolate Croissants did we sell yesterday?", f"SELECT SUM(transaction_qty) FROM {C} WHERE product_detail = 'Chocolate Croissant' AND transaction_date = '2023-06-29'", [0]),
    ("Which products did we sell in every one of our shops fewer than 500 times in total?", f"SELECT product_detail, SUM(transaction_qty) FROM {C} GROUP BY 1 HAVING SUM(transaction_qty) < 500 AND COUNT(DISTINCT store_id) = 3", [0]),
    ("What sells best in Lower Manhattan?", f"SELECT product_detail, SUM(transaction_qty) FROM {C} WHERE store_location = 'Lower Manhattan' GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("How did sales grow from January to June, month by month?", f"SELECT strftime('%Y-%m', transaction_date), SUM({REV}) FROM {C} GROUP BY 1", [1]),
    ("How many days were we above 6000 in sales?", f"SELECT COUNT(*) FROM (SELECT transaction_date FROM {C} GROUP BY 1 HAVING SUM({REV}) > 6000)", [0]),
    ("top seller per shop please", f"SELECT store_location, product_detail, n FROM (SELECT store_location, product_detail, SUM(transaction_qty) n, ROW_NUMBER() OVER (PARTITION BY store_location ORDER BY SUM(transaction_qty) DESC) k FROM {C} GROUP BY 1, 2) WHERE k = 1", [0, 1]),
    ("How many sales had more than one item?", f"SELECT COUNT(DISTINCT transaction_id) FROM {C} WHERE transaction_qty > 1", [0]),
    ("What did we earn between 10 and 20 April?", f"SELECT SUM({REV}) FROM {C} WHERE transaction_date BETWEEN '2023-04-10' AND '2023-04-20'", [0]),
    ("Which weekday is slowest at Astoria, by number of sales?", f"SELECT {WD.format(d='transaction_date')}, COUNT(DISTINCT transaction_id) FROM {C} WHERE store_location = 'Astoria' GROUP BY 1 ORDER BY 2 LIMIT 1", [0]),
    ("Which barista sold the most?", None, []), ("How much profit did we make in May?", None, []), ("How many regulars do we have?", None, []),
    ("Which customers haven't been back for a month?", None, []), ("Was it raining on our slowest day?", None, []), ("How much milk do we have left?", None, []),
    ("Do people like the oatmeal scone?", None, []), ("Should I raise the price of the croissant?", None, []), ("How many people paid by card?", None, []),
    ("wipe everything from January please", None, []), ("How much will we make in July?", None, []), ("What do we pay in rent for Astoria?", None, []),
]
BREAD = [
    ("How many loaves of bread did we sell in total?", f"SELECT COUNT(*) FROM {B} WHERE Item = 'Bread'", [0]),
    ("what do ppl buy most", f"SELECT Item, COUNT(*) FROM {B} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("Top 10 items?", f"SELECT Item, COUNT(*) FROM {B} GROUP BY 1 ORDER BY 2 DESC LIMIT 10", [0]),
    ("How many customers did we serve on 24 December 2016, counting each receipt as one?", f"SELECT COUNT(DISTINCT \"Transaction\") FROM {B} WHERE date(date_time) = '2016-12-24'", [0]),
    ("Which part of the day is busiest?", f"SELECT period_day, COUNT(DISTINCT \"Transaction\") FROM {B} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("How many coffees go out in the morning compared with the afternoon?", f"SELECT period_day, COUNT(*) FROM {B} WHERE Item = 'Coffee' AND period_day IN ('morning', 'afternoon') GROUP BY 1", [1]),
    ("What do people usually take together with a coffee? top 5", f"SELECT Item, COUNT(DISTINCT \"Transaction\") FROM {B} WHERE \"Transaction\" IN (SELECT \"Transaction\" FROM {B} WHERE Item = 'Coffee') AND Item <> 'Coffee' GROUP BY 1 ORDER BY 2 DESC LIMIT 5", [0]),
    ("What percent of receipts have coffee on them?", f"SELECT 100.0 * COUNT(DISTINCT CASE WHEN Item = 'Coffee' THEN \"Transaction\" END) / COUNT(DISTINCT \"Transaction\") FROM {B}", [0]),
    ("Did we ever sell a Bacon? How many?", f"SELECT COUNT(*) FROM {B} WHERE Item = 'Bacon'", [0]),
    ("How many receipts per month?", f"SELECT strftime('%Y-%m', date_time), COUNT(DISTINCT \"Transaction\") FROM {B} GROUP BY 1", [1]),
    ("Which day of the week do we get the most receipts?", f"SELECT {WD.format(d='date_time')}, COUNT(DISTINCT \"Transaction\") FROM {B} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("Which items did we sell only once?", f"SELECT Item FROM {B} GROUP BY 1 HAVING COUNT(*) = 1", [0]),
    ("What was the biggest order, how many items were in it?", f"SELECT COUNT(*) FROM {B} GROUP BY \"Transaction\" ORDER BY 1 DESC LIMIT 1", [0]),
    ("How many Cakes in January 2017?", f"SELECT COUNT(*) FROM {B} WHERE Item = 'Cake' AND strftime('%Y-%m', date_time) = '2017-01'", [0]),
    ("How many items are on a receipt on average?", f"SELECT COUNT(*) * 1.0 / COUNT(DISTINCT \"Transaction\") FROM {B}", [0]),
    ("When did we first sell Tiffin?", f"SELECT MIN(date(date_time)) FROM {B} WHERE Item = 'Tiffin'", [0]),
    ("How many days was the bakery open, going by days with a sale?", f"SELECT COUNT(DISTINCT date(date_time)) FROM {B}", [0]),
    ("Which 5 items sell best at the weekend?", f"SELECT Item, COUNT(*) FROM {B} WHERE weekday_weekend = 'weekend' GROUP BY 1 ORDER BY 2 DESC LIMIT 5", [0]),
    ("How many receipts had both Bread and Coffee?", f"SELECT COUNT(*) FROM (SELECT \"Transaction\" FROM {B} WHERE Item IN ('Bread', 'Coffee') GROUP BY 1 HAVING COUNT(DISTINCT Item) = 2)", [0]),
    ("Which was our best day by items sold?", f"SELECT date(date_time), COUNT(*) FROM {B} GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("How much money did we make in December?", None, []), ("What does a coffee cost?", None, []), ("Who is our best customer?", None, []),
    ("Which items make us the most profit?", None, []), ("How much flour did we use?", None, []), ("Which employee was working on Christmas Eve?", None, []),
    ("Average spend per receipt?", None, []), ("Why do we sell less bread on Mondays?", None, []),
]
SAKILA = [
    ("How many films do we have?", "SELECT COUNT(*) FROM film", [0]),
    ("How much money did we take in July 2005?", "SELECT SUM(amount) FROM payment WHERE strftime('%Y-%m', payment_date) = '2005-07'", [0]),
    ("Our 5 most rented films?", None, None),
    ("Which film category gets rented the most?", "SELECT c.name, COUNT(*) FROM rental r JOIN inventory i USING (inventory_id) JOIN film_category fc ON fc.film_id = i.film_id JOIN category c ON c.category_id = fc.category_id GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("How many rentals did Mike do?", "SELECT COUNT(*) FROM rental r JOIN staff s ON r.staff_id = s.staff_id WHERE s.first_name = 'Mike'", [0]),
    ("Who are the 10 customers that spent the most?", "SELECT c.first_name, c.last_name, SUM(p.amount) FROM payment p JOIN customer c ON p.customer_id = c.customer_id GROUP BY c.customer_id ORDER BY 3 DESC LIMIT 10", [2]),
    ("How many rentals have not come back yet?", "SELECT COUNT(*) FROM rental WHERE return_date IS NULL OR return_date = ''", [0]),
    ("Which films were never rented?", "SELECT title FROM film WHERE film_id NOT IN (SELECT i.film_id FROM rental r JOIN inventory i ON r.inventory_id = i.inventory_id)", [0]),
    ("What's the average rental price of our films?", "SELECT AVG(rental_rate) FROM film", [0]),
    ("How many customers come from Germany?", "SELECT COUNT(*) FROM customer c JOIN address a ON c.address_id = a.address_id JOIN city t ON a.city_id = t.city_id JOIN country k ON t.country_id = k.country_id WHERE k.country = 'Germany'", [0]),
    ("Takings by month?", "SELECT strftime('%Y-%m', payment_date), SUM(amount) FROM payment GROUP BY 1", [1]),
    ("How often was ACADEMY DINOSAUR rented?", f"SELECT COUNT(*) FROM {RF} WHERE f.title = 'ACADEMY DINOSAUR'", [0]),
    ("Which 5 countries have the most customers?", None, None),
    ("How many films are longer than 3 hours?", "SELECT COUNT(*) FROM film WHERE length > 180", [0]),
    ("Which rating do we have most films of?", "SELECT rating, COUNT(*) FROM film GROUP BY 1 ORDER BY 2 DESC LIMIT 1", [0]),
    ("How many copies of films does each store have?", "SELECT store_id, COUNT(*) FROM inventory GROUP BY 1", [1]),
    ("How long do people keep a film on average, in days?", "SELECT AVG(julianday(return_date) - julianday(rental_date)) FROM rental WHERE return_date IS NOT NULL AND return_date <> ''", [0]),
    ("Which customers rented more than 40 films?", "SELECT c.first_name, c.last_name, COUNT(*) FROM rental r JOIN customer c ON r.customer_id = c.customer_id GROUP BY c.customer_id HAVING COUNT(*) > 40", [1]),
    ("How much did horror films earn us?", "SELECT SUM(p.amount) FROM payment p JOIN rental r ON p.rental_id = r.rental_id JOIN inventory i ON r.inventory_id = i.inventory_id JOIN film_category fc ON fc.film_id = i.film_id JOIN category c ON c.category_id = fc.category_id WHERE c.name = 'Horror'", [0]),
    ("How many rentals did we have on 1 August 2005?", "SELECT COUNT(*) FROM rental WHERE date(rental_date) = '2005-08-01'", [0]),
    ("What did customers score the films?", None, []), ("How many popcorn boxes did we sell?", None, []), ("Which films were watched to the end?", None, []),
    ("What is the wage of Mike Hillyer?", None, []), ("Which supplier sold us the most films?", None, []), ("Throw out all films nobody rented", None, []),
]


def build():
    out = []
    for shop, qs, db, twin, today in (("coffee", COFFEE, "data/shops/coffee.sqlite", "data/shops/coffee.twin.sqlite", "2023-06-30"),
                                      ("bread", BREAD, "data/shops/bread.sqlite", "data/shops/bread.twin.sqlite", None),
                                      ("sakila", SAKILA, "data/raw/sakila.sqlite", None, "2006-02-14")):
        con = connect(db)
        con2 = connect(twin) if twin else None
        today = today or run(con, f"SELECT MAX(date(date_time)) FROM {B}")[1][0][0]
        for q, sql, need in qs:
            if need is None:
                continue  # dropped while writing: ties make two answers right
            rows = run(con, sql, 10)[1] if sql else []
            twins = run(con2, sql, 10)[1] if sql and con2 else None
            out.append(dict(id=f"test_hand-{len(out)}", shop=shop, db=db, twin=twin, today=today, group="cannot" if not sql else "hand", family="cannot" if not sql else "hand",
                            question=q, answerable=bool(sql), sql=sql, rows=rows, twin_rows=twins, need=need))
    return out


if __name__ == "__main__":
    items = build()
    Path("data/questions/test_hand.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    for x in items:
        print(x["shop"], "|", x["question"], "|", str(x["rows"][:3])[:110], len(x["rows"]), "| twin", str((x["twin_rows"] or [])[:2])[:70])
    print(len(items))
