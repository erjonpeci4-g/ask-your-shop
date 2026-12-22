"""Builds dist/ask-your-shop.zip with only what someone needs to run the app.

python make_zip.py
The 4 GB base model is not in it: start.py downloads Qwen3-1.7B. The trained add-on is.
"""
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["start.py", "app.py", "requirements.txt", "README.md", "app/page.html", "app/fonts/archivo.woff2", "app/fonts/OFL.txt",
         "app/examples/coffee_shop_sales.csv.gz", "models/ask-your-shop-lora.safetensors",
         *[f"shop/{p.name}" for p in sorted((HERE / "shop").glob("*.py"))]]

if __name__ == "__main__":
    out = HERE / "dist/ask-your-shop.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(HERE / f, f"ask-your-shop/{f}")
    print(out, f"{out.stat().st_size / 2**20:.1f} MB")
