"""
Train & Eval Demonstration with QR Tag Grouping & 1-Based Epoch Standardization
================================================================================
Runs a synthetic ML training loop logging:
- Model architecture stats to model_summary.json (separate from loss curves)
- Train-phase metrics tagged with 'train'
- Evaluation-phase metrics tagged with 'eval'
- 0-based epoch loop that the UI automatically normalizes to 1-based display
"""

import argparse
import math
import random
import time
from pathlib import Path
import qr


def main():
    parser = argparse.ArgumentParser(description="Train & Eval demo with QR tags")
    parser.add_argument("--epochs", type=int, default=4, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()

    # 1. Initialize QR run with tags and parameters
    run_id = qr.init(
        tag=["experiment", "vision-vit"],
        params={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealing",
        },
    )
    print(f"=== QR Experiment Run: {run_id} ===")

    # 2. Log Model Architecture (dedicated card in UI, no curve distortion)
    qr.log_model_summary(
        {
            "architecture": "VisionTransformer-Tiny",
            "total_parameters": 28_420_000,
            "trainable_parameters": 28_420_000,
            "embedding_dim": 384,
            "depth": 12,
            "heads": 6,
        },
        tag="train",
    )

    # 3. Log Datasets with Tags, Samples count, and Preview
    qr.log_dataset(
        name="synthetic_train_set",
        uri="data/train_v1",
        version="v1.0",
        tag="train",
        samples=5000,
        preview=[
            {"id": 1, "label": "cat", "width": 224, "height": 224, "split": "train"},
            {"id": 2, "label": "dog", "width": 224, "height": 224, "split": "train"},
            {"id": 3, "label": "bird", "width": 224, "height": 224, "split": "train"},
            {"id": 4, "label": "car", "width": 224, "height": 224, "split": "train"},
            {"id": 5, "label": "plane", "width": 224, "height": 224, "split": "train"},
        ],
    )
    qr.log_dataset(
        name="synthetic_eval_set",
        uri="data/val_v1",
        version="v1.0",
        tag="eval",
        samples=1000,
        preview=[
            {"id": 5001, "label": "cat", "width": 224, "height": 224, "split": "eval"},
            {"id": 5002, "label": "dog", "width": 224, "height": 224, "split": "eval"},
            {"id": 5003, "label": "plane", "width": 224, "height": 224, "split": "eval"},
        ],
    )

    global_step = 0
    train_loss = 2.45
    val_loss = 2.52
    train_acc = 0.22
    val_acc = 0.20

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)

    # 4. Zero-based epoch loop (0, 1, ..., epochs-1) to verify 1-based UI normalization
    print(f"Starting training across {args.epochs} epochs (0-based indexing)...")
    for epoch in range(args.epochs):
        epoch_start = time.time()
        print(f"\n--- Epoch {epoch} (UI will show Epoch {epoch + 1}) ---")

        # --- Train Phase ---
        steps_per_epoch = 4
        for step in range(steps_per_epoch):
            global_step += 1
            train_loss = max(0.15, train_loss * 0.88 + random.uniform(-0.02, 0.02))
            train_acc = min(0.96, train_acc + (1.0 - train_acc) * 0.12 + random.uniform(-0.01, 0.01))
            current_lr = args.lr * 0.5 * (1 + math.cos(math.pi * global_step / (args.epochs * steps_per_epoch)))

            qr.log_metric(
                metrics={
                    "loss": round(train_loss, 4),
                    "accuracy": round(train_acc, 4),
                    "lr": round(current_lr, 6),
                },
                step=global_step,
                epoch=epoch,
                tag="train",
                main=["loss", "accuracy"],
            )
            print(f"  [train] Step {global_step} | loss: {train_loss:.4f} | acc: {train_acc:.4f} | lr: {current_lr:.6f}")
            time.sleep(0.05)

        # --- Eval Phase ---
        val_loss = max(0.25, val_loss * 0.89 + random.uniform(-0.03, 0.03))
        val_acc = min(0.93, val_acc + (1.0 - val_acc) * 0.11 + random.uniform(-0.01, 0.01))
        val_f1 = val_acc * 0.96

        qr.log_metric(
            metrics={
                "loss": round(val_loss, 4),
                "accuracy": round(val_acc, 4),
                "f1_score": round(val_f1, 4),
            },
            step=global_step,
            epoch=epoch,
            tag="eval",
            main=["accuracy", "loss"],
        )
        print(f"  [eval]  Step {global_step} | val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f} | val_f1: {val_f1:.4f}")

        qr.log_note(
            f"Epoch {epoch + 1} finished: val_acc={val_acc:.4f}, val_loss={val_loss:.4f}",
            tag="eval",
        )

        # Save checkpoint artifact
        ckpt_path = checkpoint_dir / f"model_epoch_{epoch + 1}.pt"
        ckpt_path.write_text(f"dummy model weights epoch={epoch + 1}, val_acc={val_acc:.4f}\n", encoding="utf-8")
        qr.log_artifact(str(ckpt_path), kind="checkpoint", tag="eval", metadata={"val_acc": val_acc})

    qr.finish(status="completed", exit_code=0)
    print("\n[SUCCESS] Run completed and finalized successfully!")


if __name__ == "__main__":
    main()
