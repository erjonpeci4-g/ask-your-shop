"""Online Retail II comes as a slow Excel file with one sheet a year. Saves one sheet as parquet."""
import sys

import pandas as pd

i = int(sys.argv[1])
d = pd.read_excel("data/raw/retail2/online_retail_II.xlsx", sheet_name=i, dtype={"Invoice": str, "StockCode": str, "Description": str})
d.to_parquet(f"data/raw/retail2/{i}.parquet")
print(i, len(d))
