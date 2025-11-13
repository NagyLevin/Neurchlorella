from pathlib import Path
import pandas as pd
from PIL import Image

import torch
import torchvision.transforms as T

from model import LitResNetClassifier


def main():
    DATA_ROOT = Path("data")
    TEST_DIR = DATA_ROOT / "test"
    TEST_CSV = DATA_ROOT / "test.csv"

    df = pd.read_csv(TEST_CSV)

    # Same transform as validation
    transform = T.Compose([
        T.Resize((128, 128)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    # Load best checkpoint
    ckpt_path = Path("checkpoints/best.ckpt")
    model = LitResNetClassifier.load_from_checkpoint(str(ckpt_path))
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    ids = []
    preds = []

    with torch.no_grad():
        for _, row in df.iterrows():
            img_id = int(row["ID"])
            img_path = TEST_DIR / row["amp_path"]

            img = Image.open(img_path).convert("RGB")
            x = transform(img).unsqueeze(0).to(device)

            logits = model(x)
            pred = torch.argmax(logits, dim=1).item()

            ids.append(img_id)
            preds.append(pred)

    out = pd.DataFrame({"ID": ids, "TARGET": preds}).sort_values("ID")
    out.to_csv("solution.csv", index=False)

    print("Saved predictions to solution.csv")


if __name__ == "__main__":
    main()
