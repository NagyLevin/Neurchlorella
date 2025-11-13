from pathlib import Path
import pandas as pd

TEST_DIR = Path("data/test")

rows = []
for img_path in sorted(TEST_DIR.glob("*.png")):
    # file name without extension is the ID
    img_id = int(img_path.stem)
    rows.append({
        "ID": img_id,
        "amp_path": img_path.name   # we will treat test images as if they were "amp"
    })

df = pd.DataFrame(rows).sort_values("ID")
df.to_csv("data/test.csv", index=False)

print(f"Created data/test.csv with {len(df)} rows.")
