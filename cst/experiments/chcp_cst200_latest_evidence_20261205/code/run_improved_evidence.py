"""
Universal training script for improved Evidence model.

Can be applied to any tract classification dataset:
- CST 4-way classification
- AF Broca/non-Broca binary classification
- AF Wernicke/non-Wernicke binary classification
- Any other streamline classification task

Usage:
    python run_improved_evidence.py --config configs/cst_improved.json --fold 1
    python run_improved_evidence.py --config configs/af_broca_improved.json --fold 1
"""

import os
os.environ.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='2')

import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from datetime import datetime
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score, classification_report

from improved_evidence_model import build_improved_model


def load_config(config_path):
    """Load experiment configuration."""
    with open(config_path) as f:
        return json.load(f)


class UniversalDataLoader:
    """
    Universal data loader for any tract classification dataset.

    Compatible with existing cache structure from run_cst.py
    """

    def __init__(self, subject_ids, cache_root, num_classes, label_map=None):
        self.subject_ids = subject_ids
        self.cache_root = Path(cache_root)
        self.num_classes = num_classes
        self.label_map = label_map
        self.items = []
        self.length = 0

    def load(self):
        """Load all subjects' data."""
        offset_list = [0]

        for sid in self.subject_ids:
            # Load geometry
            g_dir = self.cache_root / 'geometry' / sid
            d = {
                'xyz': np.load(g_dir / 'xyz.npy', mmap_mode='r'),
                'labels': np.load(g_dir / 'labels.npy', mmap_mode='r'),
                'neighbors': np.load(g_dir / 'neighbors.npy', mmap_mode='r')
            }

            # Apply label mapping if provided
            if self.label_map is not None:
                d['labels'] = np.vectorize(self.label_map.get)(d['labels'])

            # Load signals
            s_dir = self.cache_root / 'signals' / sid
            d['table'] = np.load(s_dir / 'table.npy', mmap_mode='r')
            d['index'] = np.load(s_dir / 'index.npy', mmap_mode='r')

            # Load cached logits if available
            logit_dir = self.cache_root / 'frozen_logits'
            if (logit_dir / f'{sid}.npy').exists():
                d['z'] = np.load(logit_dir / f'{sid}.npy', mmap_mode='r')

            self.items.append(d)
            offset_list.append(offset_list[-1] + len(d['labels']))

        self.offset = np.array(offset_list)
        self.length = int(self.offset[-1])
        print(f"Loaded {len(self.items)} subjects, {self.length} samples")
        return self

    def batch(self, ix, geometry=False):
        """
        Retrieve a batch by global indices.

        Args:
            ix: array of global indices
            geometry: if True, include xyz and neighbors (slower)

        Returns:
            dict with batch data
        """
        own = np.searchsorted(self.offset[1:], ix, side='right')
        n = len(ix)

        out = {
            'y': np.empty(n, np.int64),
            'ep': np.empty((n, 6), np.float32)
        }

        if geometry:
            out['xyz'] = np.empty((n, 3, 25), np.float32)
            out['neighbors'] = np.empty((n, 20, 3, 25), np.float32)
        else:
            out['z'] = np.empty((n, max(4, self.num_classes)), np.float32)
            out['bold'] = np.empty((n, 2, 288), np.float32)

        for o in np.unique(own):
            pos = np.flatnonzero(own == o)
            rows = ix[pos] - self.offset[o]
            s = self.items[o]
            x = s['xyz'][rows]

            out['y'][pos] = s['labels'][rows]
            out['ep'][pos] = x[:, [0, -1], :].reshape(-1, 6)

            if geometry:
                out['xyz'][pos] = x.transpose(0, 2, 1)
                out['neighbors'][pos] = s['xyz'][s['neighbors'][rows]].transpose(0, 1, 3, 2)
            else:
                out['z'][pos] = s['z'][rows]
                out['bold'][pos] = s['table'][s['index'][rows]]

        return out

    def batches(self, batch_size=512, shuffle=None):
        """Generate batches."""
        ix = np.arange(self.length, dtype=np.int32)
        if shuffle is not None:
            np.random.default_rng(shuffle).shuffle(ix)

        for start in range(0, len(ix), batch_size):
            part = ix[start:start + batch_size]
            if len(part) == 1:
                part = np.r_[part, part]  # Avoid single-sample batches
            yield part


def train_epoch(model, data_loader, optimizer, device, epoch, seed):
    """Train one epoch."""
    model.train()

    total_loss = 0.0
    total_cls_loss = 0.0
    total_aux_loss = 0.0
    correct = 0
    total = 0

    for ix in data_loader.batches(batch_size=512, shuffle=seed * 1000 + epoch):
        batch_data = data_loader.batch(ix, geometry=False)

        # Convert to tensors
        z = torch.from_numpy(batch_data['z']).to(device)
        ep = torch.from_numpy(batch_data['ep']).to(device)
        bold = torch.from_numpy(batch_data['bold']).to(device)
        labels = torch.from_numpy(batch_data['y']).to(device)

        # Forward
        optimizer.zero_grad()
        logits, diagnostics = model.forward_cached(z, ep, bold)

        # Classification loss
        cls_loss = F.cross_entropy(logits, labels)

        # Evidence auxiliary loss
        aux_loss = model.get_auxiliary_loss(labels)

        # Total loss
        loss = cls_loss + 0.1 * aux_loss

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        # Metrics
        total_loss += loss.item() * len(labels)
        total_cls_loss += cls_loss.item() * len(labels)
        total_aux_loss += aux_loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()
        total += len(labels)

    return {
        'loss': total_loss / total,
        'cls_loss': total_cls_loss / total,
        'aux_loss': total_aux_loss / total,
        'accuracy': correct / total
    }


def evaluate(model, data_loader, device, temperature=1.0, return_predictions=False):
    """Evaluate on validation/test set."""
    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []
    all_base_preds = []

    with torch.no_grad():
        for ix in data_loader.batches(batch_size=512, shuffle=None):
            batch_data = data_loader.batch(ix, geometry=False)

            z = torch.from_numpy(batch_data['z']).to(device)
            ep = torch.from_numpy(batch_data['ep']).to(device)
            bold = torch.from_numpy(batch_data['bold']).to(device)
            labels = batch_data['y']

            # Forward
            logits, diagnostics = model.forward_cached(z, ep, bold)

            # Calibrated probabilities
            probs = F.softmax(logits / temperature, dim=1).cpu().numpy()

            all_preds.append(logits.argmax(1).cpu().numpy())
            all_probs.append(probs)
            all_labels.append(labels)
            all_base_preds.append(z[:, :model.num_classes].argmax(1).cpu().numpy())

    # Aggregate
    preds = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)
    base_preds = np.concatenate(all_base_preds)

    # Compute metrics
    num_classes = model.num_classes

    accuracy = (preds == labels).mean()
    base_accuracy = (base_preds == labels).mean()
    macro_f1 = f1_score(labels, preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(labels, preds, average='weighted', zero_division=0)

    # AUC
    if num_classes == 2:
        auc = roc_auc_score(labels, probs[:, 1])
    else:
        try:
            auc = roc_auc_score(labels, probs, multi_class='ovr', average='macro')
        except ValueError:
            auc = 0.0

    # Confusion matrix
    cm = confusion_matrix(labels, preds, labels=range(num_classes))

    # Per-class F1
    per_class_f1 = f1_score(labels, preds, average=None, zero_division=0)

    metrics = {
        'accuracy': float(accuracy),
        'base_accuracy': float(base_accuracy),
        'improvement': float(accuracy - base_accuracy),
        'macro_f1': float(macro_f1),
        'weighted_f1': float(weighted_f1),
        'macro_auc': float(auc),
        'per_class_f1': per_class_f1.tolist(),
        'confusion_matrix': cm.tolist(),
        'num_samples': len(labels)
    }

    if return_predictions:
        return metrics, {'preds': preds, 'probs': probs, 'labels': labels}
    else:
        return metrics


def main():
    parser = argparse.ArgumentParser(description='Train improved Evidence model')
    parser.add_argument('--config', type=str, required=True, help='Config JSON path')
    parser.add_argument('--fold', type=int, required=True, help='Fold number')
    parser.add_argument('--output', type=str, default=None, help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(json.dumps(config, indent=2))

    # Setup output directory
    if args.output is None:
        args.output = config.get('output_dir', './runs')

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = config.get('experiment_name', 'improved_evidence')
    run_dir = Path(args.output) / f"{exp_name}_fold{args.fold}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {run_dir}")

    # Save config
    config['fold'] = args.fold
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Seed
    seed = config['seed'] + args.fold * 100
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Load data
    print("\n=== Loading Data ===")
    fold_key = f"fold_{args.fold}"

    label_map = config['data'].get('label_map', None)
    if label_map is not None:
        label_map = {int(k): int(v) for k, v in label_map.items()}
        print(f"Using label mapping: {label_map}")

    train_loader = UniversalDataLoader(
        subject_ids=config['data'][fold_key]['train'],
        cache_root=config['data']['cache_root'],
        num_classes=config['model']['num_classes'],
        label_map=label_map
    ).load()

    val_loader = UniversalDataLoader(
        subject_ids=config['data'][fold_key]['val'],
        cache_root=config['data']['cache_root'],
        num_classes=config['model']['num_classes'],
        label_map=label_map
    ).load()

    test_loader = UniversalDataLoader(
        subject_ids=config['data'][fold_key]['test'],
        cache_root=config['data']['cache_root'],
        num_classes=config['model']['num_classes'],
        label_map=label_map
    ).load()

    # Build model
    print("\n=== Building Model ===")
    model = build_improved_model(
        num_classes=config['model']['num_classes'],
        frozen_backbone_path=config['model']['frozen_backbone_path'].format(fold=args.fold),
        use_cross_attention=config['model'].get('use_cross_attention', False),
        use_transformer=config['model'].get('use_transformer', False),
        max_correction=config['model'].get('max_correction', 2.0),
        device=device
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model has {num_params:,} trainable parameters")
    print(f"Architecture options:")
    print(f"  - Cross-attention: {config['model'].get('use_cross_attention', False)}")
    print(f"  - Transformer encoder: {config['model'].get('use_transformer', False)}")

    # Optimizer
    print("\n=== Training ===")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.001},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}
    ], lr=config['training']['learning_rate'])

    # Scheduler
    num_epochs = config['training']['epochs']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Training loop
    history = []
    best_val_f1 = 0.0
    patience = config['training'].get('early_stopping_patience', 15)
    patience_counter = 0

    for epoch in range(1, num_epochs + 1):
        # Train
        train_metrics = train_epoch(model, train_loader, optimizer, device, epoch, seed)

        # Validate
        val_metrics = evaluate(model, val_loader, device)

        # Combine metrics
        metrics = {
            'epoch': epoch,
            'lr': optimizer.param_groups[0]['lr'],
            'train': train_metrics,
            'val': val_metrics
        }
        history.append(metrics)

        # Print
        print(f"\nEpoch {epoch}/{num_epochs} [LR={metrics['lr']:.6f}]")
        print(f"  [Train] Loss={train_metrics['loss']:.4f}, "
              f"Cls={train_metrics['cls_loss']:.4f}, "
              f"Aux={train_metrics['aux_loss']:.4f}, "
              f"Acc={train_metrics['accuracy']:.4f}")
        print(f"  [Val] Acc={val_metrics['accuracy']:.4f} "
              f"(base={val_metrics['base_accuracy']:.4f}, "
              f"Δ={val_metrics['improvement']:+.4f}), "
              f"F1={val_metrics['macro_f1']:.4f}, "
              f"AUC={val_metrics['macro_auc']:.4f}")

        # Save best model
        val_f1 = val_metrics['macro_f1']
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'config': config
            }, run_dir / 'best_model.pt')
            print(f"  → Saved best model (F1={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  → Early stopping (no improvement for {patience} epochs)")
                break

        scheduler.step()

    # Save training history
    with open(run_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    # Final evaluation on test set
    print("\n=== Final Evaluation ===")
    checkpoint = torch.load(run_dir / 'best_model.pt', map_location=device)
    model.load_state_dict(checkpoint['model_state'])

    test_metrics, test_preds = evaluate(model, test_loader, device, return_predictions=True)

    print("\nTest Results:")
    print(f"  Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Base Accuracy: {test_metrics['base_accuracy']:.4f}")
    print(f"  Improvement: {test_metrics['improvement']:+.4f}")
    print(f"  Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"  Weighted F1: {test_metrics['weighted_f1']:.4f}")
    print(f"  Macro AUC: {test_metrics['macro_auc']:.4f}")
    print(f"  Per-class F1: {test_metrics['per_class_f1']}")
    print(f"  Confusion Matrix:\n{np.array(test_metrics['confusion_matrix'])}")

    # Save results
    with open(run_dir / 'test_results.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)

    # Save predictions
    np.savez(run_dir / 'test_predictions.npz',
             preds=test_preds['preds'],
             probs=test_preds['probs'],
             labels=test_preds['labels'])

    print(f"\n✓ Experiment complete! Results saved to {run_dir}")


if __name__ == '__main__':
    main()
