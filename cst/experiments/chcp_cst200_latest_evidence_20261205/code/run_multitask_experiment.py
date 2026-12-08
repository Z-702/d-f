"""
Unified training script for multi-task CST and AF classification.

Usage:
    python run_multitask_experiment.py --config configs/multitask_config.json

Features:
1. Single unified model for CST 4-way, AF Broca, AF Wernicke
2. Shared BOLD encoder with bidirectional symmetry
3. Task-specific Evidence heads with class-adaptive priors
4. Mixed-batch or interleaved training
5. Task-specific gate networks for selective correction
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
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score

from multitask_evidence_model import build_multitask_model, MultiTaskEvidenceModel, MultiTaskGate
from multitask_training import MultiTaskDataManager, MixedBatchTrainer, InterleavedTrainer


def load_config(config_path):
    """Load experiment configuration."""
    with open(config_path) as f:
        return json.load(f)


def setup_data(config):
    """
    Setup data managers for all tasks.

    Returns:
        train_mgr, val_mgr, test_mgr
    """
    cache_root = Path(config['data']['cache_root'])

    # Task configurations
    task_configs = {}
    for split in ['train', 'val', 'test']:
        task_configs[split] = {}

        # CST 4-way task
        if 'cst' in config['tasks']:
            task_configs[split]['cst_4way'] = {
                'subjects': config['data']['cst'][split],
                'num_classes': 4,
                'label_map': None
            }

        # AF Broca task
        if 'af_broca' in config['tasks']:
            task_configs[split]['af_broca'] = {
                'subjects': config['data']['af'][split],
                'num_classes': 2,
                'label_map': config.get('label_maps', {}).get('af_broca', None)
            }

        # AF Wernicke task
        if 'af_wernicke' in config['tasks']:
            task_configs[split]['af_wernicke'] = {
                'subjects': config['data']['af'][split],
                'num_classes': 2,
                'label_map': config.get('label_maps', {}).get('af_wernicke', None)
            }

    # Create data managers
    managers = {}
    for split in ['train', 'val', 'test']:
        mgr = MultiTaskDataManager(cache_root, task_configs[split])
        mgr.load_all()
        managers[split] = mgr
        print(f"[{split.upper()}] Loaded {len(mgr.pools)} tasks:")
        for tid, pool in mgr.pools.items():
            print(f"  - {tid}: {pool.length} samples from {len(pool.subject_ids)} subjects")

    return managers['train'], managers['val'], managers['test']


def evaluate(model, data_manager, device, temperature=1.0):
    """
    Evaluate model on all tasks.

    Returns:
        metrics: dict with per-task metrics
    """
    model.eval()
    results = {}

    for task_id, pool in data_manager.pools.items():
        all_preds = []
        all_probs = []
        all_labels = []

        with torch.no_grad():
            for ix in pool.batches(batch_size=512, shuffle=None):
                batch_data = pool.batch(ix, geometry=False)

                batch = {
                    'z': torch.from_numpy(batch_data['z']).to(device),
                    'ep': torch.from_numpy(batch_data['ep']).to(device),
                    'bold': torch.from_numpy(batch_data['bold']).to(device)
                }
                labels = batch_data['y']

                logits, _ = model.forward_cached(
                    batch['z'], batch['ep'], batch['bold'], task_id
                )
                probs = F.softmax(logits / temperature, dim=1).cpu().numpy()

                all_preds.append(logits.argmax(1).cpu().numpy())
                all_probs.append(probs)
                all_labels.append(labels)

        # Aggregate predictions
        preds = np.concatenate(all_preds)
        probs = np.concatenate(all_probs)
        labels = np.concatenate(all_labels)

        # Compute metrics
        accuracy = (preds == labels).mean()
        macro_f1 = f1_score(labels, preds, average='macro')
        weighted_f1 = f1_score(labels, preds, average='weighted')

        num_classes = pool.num_classes
        if num_classes == 2:
            auc = roc_auc_score(labels, probs[:, 1])
        else:
            auc = roc_auc_score(labels, probs, multi_class='ovr', average='macro')

        cm = confusion_matrix(labels, preds, labels=range(num_classes))

        results[task_id] = {
            'accuracy': float(accuracy),
            'macro_f1': float(macro_f1),
            'weighted_f1': float(weighted_f1),
            'macro_auc': float(auc),
            'confusion_matrix': cm.tolist(),
            'num_samples': len(labels)
        }

    return results


def train_evidence_model(config, model, train_mgr, val_mgr, device, run_dir):
    """Train the Evidence model using multi-task learning."""
    # Optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.001},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}
    ], lr=config['training']['learning_rate'])

    # Scheduler
    num_epochs = config['training']['evidence_epochs']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    # Task weights
    task_weights = config['training'].get('task_weights', None)
    if task_weights is None and config['training']['strategy'] == 'mixed_batch':
        task_weights = train_mgr.get_task_weights()
        print(f"Auto-computed task weights: {task_weights}")

    # Trainer
    if config['training']['strategy'] == 'mixed_batch':
        trainer = MixedBatchTrainer(
            model, None, train_mgr, optimizer, device, task_weights
        )
    elif config['training']['strategy'] == 'interleaved':
        trainer = InterleavedTrainer(
            model, None, train_mgr, optimizer, device
        )
    else:
        raise ValueError(f"Unknown strategy: {config['training']['strategy']}")

    # Training loop
    history = []
    best_val_metric = 0.0
    patience = config['training'].get('early_stopping_patience', 10)
    patience_counter = 0

    for epoch in range(1, num_epochs + 1):
        # Train
        train_metrics = trainer.train_epoch(epoch, seed=config['seed'])
        train_metrics['epoch'] = epoch
        train_metrics['lr'] = optimizer.param_groups[0]['lr']

        # Validate
        val_metrics = evaluate(model, val_mgr, device)
        train_metrics['val'] = val_metrics

        # Aggregate validation score (average macro F1 across tasks)
        avg_val_f1 = np.mean([m['macro_f1'] for m in val_metrics.values()])
        train_metrics['avg_val_f1'] = avg_val_f1

        # Save history
        history.append(train_metrics)

        # Print summary
        print(f"\nEpoch {epoch}/{num_epochs} [LR={train_metrics['lr']:.6f}]")
        if config['training']['strategy'] == 'mixed_batch':
            for tid, m in train_metrics.items():
                if tid not in ['epoch', 'lr', 'val', 'avg_val_f1']:
                    print(f"  [Train-{tid}] Loss={m['loss']:.4f}, Acc={m['accuracy']:.4f}")
        for tid, m in val_metrics.items():
            print(f"  [Val-{tid}] F1={m['macro_f1']:.4f}, Acc={m['accuracy']:.4f}, AUC={m['macro_auc']:.4f}")
        print(f"  [Avg] Val F1 = {avg_val_f1:.4f}")

        # Save checkpoint
        if avg_val_f1 > best_val_metric:
            best_val_metric = avg_val_f1
            patience_counter = 0
            checkpoint_path = run_dir / 'best_evidence_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'config': config
            }, checkpoint_path)
            print(f"  → Saved best model (F1={best_val_metric:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  → Early stopping (no improvement for {patience} epochs)")
                break

        scheduler.step()

    # Save final history
    with open(run_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    return model, history


def train_gate_networks(config, model, gate, train_mgr, val_mgr, device, run_dir):
    """Train task-specific gate networks."""
    # TODO: Implement gate training
    # This requires:
    # 1. Generate predictions from trained Evidence model
    # 2. Extract gate features (confidence, margin, correction, etc.)
    # 3. Label each correction as helpful/neutral/harmful
    # 4. Train gate classifier
    # 5. Determine acceptance threshold on validation set
    print("\n[Gate Training] Not implemented yet - using Evidence corrections directly")
    return gate


def main():
    parser = argparse.ArgumentParser(description='Multi-task Evidence training')
    parser.add_argument('--config', type=str, required=True, help='Path to config JSON')
    parser.add_argument('--output', type=str, default='./runs', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device')
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)
    print(json.dumps(config, indent=2))

    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = Path(args.output) / f"multitask_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nOutput directory: {run_dir}")

    # Save config
    with open(run_dir / 'config.json', 'w') as f:
        json.dump(config, f, indent=2)

    # Device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Random seed
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

    # Load data
    print("\n=== Loading Data ===")
    train_mgr, val_mgr, test_mgr = setup_data(config)

    # Build model
    print("\n=== Building Model ===")
    model, gate = build_multitask_model(
        frozen_backbone_path=config['model']['frozen_backbone_path'],
        device=device
    )
    print(f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters")

    # Train Evidence model
    print("\n=== Training Evidence Model ===")
    model, history = train_evidence_model(config, model, train_mgr, val_mgr, device, run_dir)

    # Train gate networks (optional)
    if config['training'].get('use_gate', False):
        print("\n=== Training Gate Networks ===")
        gate = train_gate_networks(config, model, gate, train_mgr, val_mgr, device, run_dir)

    # Final evaluation
    print("\n=== Final Evaluation ===")
    checkpoint = torch.load(run_dir / 'best_evidence_model.pt', map_location=device)
    model.load_state_dict(checkpoint['model_state'])

    test_metrics = evaluate(model, test_mgr, device)
    print("\nTest Results:")
    for tid, m in test_metrics.items():
        print(f"[{tid}]")
        print(f"  Accuracy: {m['accuracy']:.4f}")
        print(f"  Macro F1: {m['macro_f1']:.4f}")
        print(f"  Weighted F1: {m['weighted_f1']:.4f}")
        print(f"  Macro AUC: {m['macro_auc']:.4f}")
        print(f"  Confusion Matrix:\n{np.array(m['confusion_matrix'])}")

    # Save final results
    with open(run_dir / 'test_results.json', 'w') as f:
        json.dump(test_metrics, f, indent=2)

    print(f"\n✓ Experiment complete! Results saved to {run_dir}")


if __name__ == '__main__':
    main()
