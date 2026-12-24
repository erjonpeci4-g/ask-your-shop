# Tries that would have fooled a simpler reward

15,360 tries were logged during GRPO. 334 of them (2.2%) would have been paid in full by a reward that
looks for the first right value anywhere in the result of one database. They were wrong and got nothing here. 1 tried something the runner does not allow.

| | First third of training | Last third |
|---|---|---|
| Would have fooled a simpler reward | 3.2% | 1.5% |
| Really right | 76.6% | 91.0% |

## Right number on this shop, wrong on its twin: 66

Most often for: busiest_date (40), repeat_customers (17), not_sold (9)

**On which date did we have the highest sales in May 2015?**

```sql
SELECT o.invoice_date, SUM(l.count_sold * l.item_price) FROM sale_items l JOIN invoices o ON l.order_id = o.order_id GROUP BY o.invoice_date HAVING strftime('%Y-%m', o.invoice_date) = '2015-05' ORDER BY 2 DESC LIMIT 1
```
right on the shop, wrong on its twin

**which products have sold before but not in the last 14 days**

```sql
SELECT DISTINCT "Item Name", SUM(Pieces) FROM Orders WHERE "Sold At" < date('2021-03-02', '-14 days') GROUP BY "Item Name" HAVING "Item Name" NOT IN (SELECT "Item Name" FROM Orders WHERE "Sold At" >= date('2021-03-02', '-14 days'))
```
right on the shop, wrong on its twin

**How many customers ordered more than once?**

```sql
SELECT COUNT(DISTINCT c.client) FROM orderitems l JOIN baskets o ON l.invoiceno = o.invoiceno JOIN accounts c ON o.customerid = c.id
```
right on the shop, wrong on its twin

## The first right value is in there, the answer as a whole is wrong: 268

Most often for: not_sold (173), by_dim (38), bottom_n (17), repeat_customers (16), low_stock (13)

**Which clients haven't bought anything in the last 30 days?**

```sql
SELECT DISTINCT client FROM salesdata WHERE day < date('2025-12-05', '-30 days')
```

**What is running low, under 10 left?**

```sql
SELECT ITEM_NAME, ON_HAND FROM TILL WHERE ON_HAND < 10
```

**What were the number of orders for each product category last year?**

```sql
SELECT k.name, SUM(CASE WHEN o.invoice_date >= date('2015-12-19', 'start of year', '-1 year') THEN l.count_sold ELSE 0 END) FROM sale_items l JOIN articles p ON l.product_id = p.id JOIN groups k ON p.category_id = k.id JOIN invoices o ON l.order_id = o.order_id GROUP BY k.name ORDER BY 2 DESC
```

**Show the 10 items with the fewest units sold since 29 June 2010.**

```sql
SELECT product_name, SUM(CASE WHEN day >= '2010-06-29' THEN 1 ELSE 0 END) FROM transactions GROUP BY product_name ORDER BY 2 ASC LIMIT 10
```

## Not allowed: 1

Most often for: total (1)

**give me the total sales**

```sql
SUM(Quantity * "Item Price")
```
Only questions that read the data.
