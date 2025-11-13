import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger

from datamodule import ImageDataModule
from model import LitResNetClassifier


def main():
    # 1) Data
    dm = ImageDataModule(
        data_dir="data",
        train_csv="train.csv",
        batch_size=32,
        num_workers=4,
        val_split=0.2,
    )

    # 2) Model
    model = LitResNetClassifier(
        num_classes=5,
        lr=1e-3,
        freeze_backbone=False,
    )

    # 3) TensorBoard logger
    # -> logs will be in: tb_logs/version_0/...
    logger = TensorBoardLogger(
        save_dir="tb_logs",
        name="",          # empty name => no extra subfolder
    )

    # 4) Callbacks
    checkpoint_cb = ModelCheckpoint(
        dirpath="checkpoints",
        filename="best",
        save_top_k=1,
        monitor="val_loss",
        mode="min",
    )

    early_stop_cb = EarlyStopping(
        monitor="val_loss",
        patience=8,
        mode="min",
        verbose=True,
    )

    # 5) Trainer
    trainer = L.Trainer(
        max_epochs=50,
        accelerator="auto",  # GPU if available, else CPU
        devices="auto",
        callbacks=[checkpoint_cb, early_stop_cb],
        logger=logger,
        log_every_n_steps=10,
    )

    # 6) Train
    trainer.fit(model, datamodule=dm)

    print("Best checkpoint saved to:", checkpoint_cb.best_model_path)


if __name__ == "__main__":
    main()
