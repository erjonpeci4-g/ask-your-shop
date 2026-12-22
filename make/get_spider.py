"""Fetches the Spider databases we use (CC BY-SA 4.0): shop-like ones for training, all 20 dev ones for the check."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

RAW = Path("data/raw")
SHOPLIKE = """store_1 department_store customers_and_addresses products_gen_characteristics customers_and_invoices
customers_card_transactions tracking_orders store_product shop_membership product_catalog coffee_shop products_for_hire
customer_deliveries manufacturer customers_campaigns_ecommerce customers_and_products_contacts manufactory_1 wine_1
restaurant_1 customer_complaints company_office""".split()  # sakila_1 is left out: Sakila is a test shop

if __name__ == "__main__":
    dev = pd.read_parquet(RAW / "spider_validation.parquet").db_id.unique().tolist()
    (RAW / "spider").mkdir(exist_ok=True)

    def get(db):
        to = RAW / f"spider/{db}.sqlite"
        if not to.exists():
            try:
                urlretrieve(f"https://huggingface.co/datasets/prem-research/spider/resolve/main/database/{db}/{db}.sqlite", to)
            except Exception as e:
                return f"{db}: {e}"

    with ThreadPoolExecutor(6) as pool:
        print([x for x in pool.map(get, SHOPLIKE + dev) if x] or "all there")
