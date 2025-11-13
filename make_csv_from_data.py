from pathlib import Path
import pandas as pd

# Adjust this if your root is different
DATA_ROOT = Path("data")
TRAIN_ROOT = DATA_ROOT / "train"

# 1) find all class folders and give them numeric labels
class_dirs = sorted(d for d in TRAIN_ROOT.iterdir() if d.is_dir())
class_to_label = {d.name: i for i, d in enumerate(class_dirs)}

print("Found classes:")
for name, label in class_to_label.items():
    print(f"  {label}: {name}")

rows = []
sample_id = 1

for class_dir in class_dirs:
    class_name = class_dir.name
    label = class_to_label[class_name]

    # 2) we use *_amp.png as the "main" file for each sample
    for amp_path in class_dir.glob("*_amp.png"):
        # build corresponding mask/phase filenames
        # example: something_amp.png -> something_mask.png / something_phase.png
        base = amp_path.name.replace("_amp.png", "")

        mask_path = amp_path.with_name(base + "_mask.png")
        phase_path = amp_path.with_name(base + "_phase.png")

        if not mask_path.exists() or not phase_path.exists():
            print(f"WARNING: missing mask/phase for {amp_path.name}")
            continue

        rows.append({
            "ID": sample_id,
            "class_name": class_name,
            "TARGET": label,
            # paths relative to data/train
            "amp_path": f"{class_name}/{amp_path.name}",
            "mask_path": f"{class_name}/{mask_path.name}",
            "phase_path": f"{class_name}/{phase_path.name}",
        })
        sample_id += 1

# 3) save to CSV
df = pd.DataFrame(rows)
out_path = DATA_ROOT / "train.csv"
df.to_csv(out_path, index=False)

print(f"\nWrote {len(df)} rows to {out_path}")
