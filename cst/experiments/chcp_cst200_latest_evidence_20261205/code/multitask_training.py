"""
Multi-task training strategy for CST and AF classification.

Training strategies:
1. Sequential training: Train each task separately (baseline)
2. Interleaved training: Alternate between tasks each epoch
3. Mixed-batch training: Sample from all tasks in each batch
4. Curriculum learning: Easy tasks first, then hard tasks
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import json


class TaskDataPool:
    """Data pool for a specific task with lazy loading."""

    def __init__(self, task_id, subject_ids, cache_root, num_classes):
        self.task_id = task_id
        self.subject_ids = subject_ids
        self.cache_root = Path(cache_root)
        self.num_classes = num_classes
        self.items = []
        self.offset = None
        self.length = 0

    def load(self):
        """Load data from cache."""
        for sid in self.subject_ids:
            # Load geometry cache
            g_dir = self.cache_root / 'geometry' / sid
            d = {
                'xyz': np.load(g_dir / 'xyz.npy', mmap_mode='r'),
                'labels': np.load(g_dir / 'labels.npy', mmap_mode='r'),
                'neighbors': np.load(g_dir / 'neighbors.npy', mmap_mode='r')
            }

            # Load signal cache
            s_dir = self.cache_root / 'signals' / sid
            d['table'] = np.load(s_dir / 'table.npy', mmap_mode='r')
            d['index'] = np.load(s_dir / 'index.npy', mmap_mode='r')

            # Load cached logits if available
            logit_dir = self.cache_root / 'frozen_logits'
            if (logit_dir / f'{sid}.npy').exists():
                d['z'] = np.load(logit_dir / f'{sid}.npy', mmap_mode='r')

            self.items.append(d)

        self.offset = np.r_[0, np.cumsum([len(s['labels']) for s in self.items])]
        self.length = int(self.offset[-1])
        return self

    def batch(self, ix, geometry=False):
        """
        Retrieve a batch of data.

        Args:
            ix: array of global indices
            geometry: whether to include xyz and neighbors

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
            out['z'] = np.empty((n, self.num_classes), np.float32)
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


class MultiTaskDataManager:
    """
    Manages data loading and batching for multiple tasks.

    Handles:
    - CST 4-way classification (face, hand, leg, trunk)
    - AF Broca binary classification (using AF samples)
    - AF Wernicke binary classification (using AF samples)
    """

    def __init__(self, cache_root, task_configs):
        """
        Args:
            cache_root: path to data cache
            task_configs: dict mapping task_id to config dict with:
                - subjects: list of subject IDs
                - num_classes: int
                - label_map: optional dict for label remapping
        """
        self.cache_root = Path(cache_root)
        self.task_configs = task_configs
        self.pools = {}

    def load_task(self, task_id):
        """Load data for a specific task."""
        config = self.task_configs[task_id]
        pool = TaskDataPool(
            task_id=task_id,
            subject_ids=config['subjects'],
            cache_root=self.cache_root,
            num_classes=config['num_classes']
        )
        pool.load()
        self.pools[task_id] = pool
        return pool

    def load_all(self):
        """Load all tasks."""
        for task_id in self.task_configs.keys():
            self.load_task(task_id)
        return self

    def get_mixed_batch_generator(self, batch_size=512, task_sampling='uniform', seed=None):
        """
        Generate mixed batches from multiple tasks.

        Args:
            batch_size: samples per batch per task
            task_sampling: 'uniform' or 'weighted' or 'sequential'
            seed: random seed

        Yields:
            dict mapping task_id to (batch_dict, labels)
        """
        rng = np.random.default_rng(seed)
        task_ids = list(self.pools.keys())

        # Initialize task batch generators
        generators = {
            tid: self.pools[tid].batches(batch_size, shuffle=seed)
            for tid in task_ids
        }

        # Determine task sampling weights
        if task_sampling == 'uniform':
            weights = np.ones(len(task_ids)) / len(task_ids)
        elif task_sampling == 'weighted':
            # Weight by dataset size
            sizes = np.array([self.pools[tid].length for tid in task_ids])
            weights = sizes / sizes.sum()
        else:
            raise ValueError(f"Unknown sampling strategy: {task_sampling}")

        # Generate mixed batches
        exhausted = {tid: False for tid in task_ids}
        while not all(exhausted.values()):
            mixed_batch = {}

            for tid in task_ids:
                if exhausted[tid]:
                    continue

                try:
                    ix = next(generators[tid])
                    batch_data = self.pools[tid].batch(ix, geometry=False)

                    # Convert to tensors
                    batch_dict = {
                        'xyz': None,  # Not needed with cached logits
                        'neighbors': None,
                        'endpoint': batch_data['ep'],
                        'bold': batch_data['bold']
                    }
                    if 'z' in batch_data:
                        batch_dict['z'] = batch_data['z']

                    mixed_batch[tid] = (batch_dict, batch_data['y'])

                except StopIteration:
                    exhausted[tid] = True

            if mixed_batch:
                yield mixed_batch

    def get_task_weights(self):
        """Compute loss weights based on task sizes (optional)."""
        sizes = {tid: self.pools[tid].length for tid in self.pools.keys()}
        total = sum(sizes.values())
        # Inverse frequency weighting
        return {tid: total / (len(sizes) * size) for tid, size in sizes.items()}


# ===== Training strategies =====

class InterleavedTrainer:
    """
    Interleaved multi-task training.

    Alternates between tasks each epoch:
    Epoch 1: CST → Epoch 2: Broca → Epoch 3: Wernicke → repeat
    """

    def __init__(self, model, gate, data_manager, optimizer, device='cuda'):
        self.model = model
        self.gate = gate
        self.data_manager = data_manager
        self.optimizer = optimizer
        self.device = device
        self.task_cycle = list(data_manager.pools.keys())

    def train_epoch(self, task_id, epoch_num, seed):
        """Train one epoch on a specific task."""
        self.model.train()
        pool = self.data_manager.pools[task_id]

        total_loss = 0.0
        correct = 0
        total = 0

        for ix in pool.batches(batch_size=512, shuffle=seed * 1000 + epoch_num):
            batch_data = pool.batch(ix, geometry=False)

            # Convert to tensors
            batch = {
                k: torch.from_numpy(v).to(self.device)
                for k, v in batch_data.items() if k != 'y'
            }
            labels = torch.from_numpy(batch_data['y']).to(self.device)

            # Forward pass (using cached logits)
            self.optimizer.zero_grad()
            logits, _ = self.model.forward_cached(
                batch['z'], batch['ep'], batch['bold'], task_id
            )

            # Loss
            loss = F.cross_entropy(logits, labels)
            aux_loss = self.model.get_auxiliary_loss(labels, task_id)
            total_loss_batch = loss + 0.1 * aux_loss

            # Backward
            total_loss_batch.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()

            # Metrics
            total_loss += total_loss_batch.item() * len(labels)
            correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)

        return {
            'task': task_id,
            'loss': total_loss / total,
            'accuracy': correct / total
        }

    def train(self, num_epochs, seed=42):
        """Full training loop."""
        history = []

        for epoch in range(1, num_epochs + 1):
            # Cycle through tasks
            task_id = self.task_cycle[(epoch - 1) % len(self.task_cycle)]
            metrics = self.train_epoch(task_id, epoch, seed)
            metrics['epoch'] = epoch
            history.append(metrics)

            print(f"Epoch {epoch} [{task_id}]: "
                  f"Loss = {metrics['loss']:.4f}, "
                  f"Acc = {metrics['accuracy']:.4f}")

        return history


class MixedBatchTrainer:
    """
    Mixed-batch multi-task training.

    Each batch contains samples from all tasks simultaneously.
    """

    def __init__(self, model, gate, data_manager, optimizer, device='cuda',
                 task_weights=None):
        self.model = model
        self.gate = gate
        self.data_manager = data_manager
        self.optimizer = optimizer
        self.device = device
        self.task_weights = task_weights or {
            tid: 1.0 for tid in data_manager.pools.keys()
        }

    def train_epoch(self, epoch_num, seed):
        """Train one epoch with mixed batches."""
        self.model.train()
        generator = self.data_manager.get_mixed_batch_generator(
            batch_size=512,
            task_sampling='uniform',
            seed=seed * 1000 + epoch_num
        )

        epoch_metrics = {tid: {'loss': 0.0, 'correct': 0, 'total': 0}
                         for tid in self.data_manager.pools.keys()}

        for mixed_batch in generator:
            self.optimizer.zero_grad()
            batch_loss = 0.0

            for task_id, (batch_dict, labels_np) in mixed_batch.items():
                # Convert to tensors
                batch = {
                    'z': torch.from_numpy(batch_dict['z']).to(self.device),
                    'ep': torch.from_numpy(batch_dict['endpoint']).to(self.device),
                    'bold': torch.from_numpy(batch_dict['bold']).to(self.device)
                }
                labels = torch.from_numpy(labels_np).to(self.device)

                # Forward
                logits, _ = self.model.forward_cached(
                    batch['z'], batch['ep'], batch['bold'], task_id
                )

                # Loss
                loss = F.cross_entropy(logits, labels)
                aux_loss = self.model.get_auxiliary_loss(labels, task_id)
                weighted_loss = self.task_weights[task_id] * (loss + 0.1 * aux_loss)
                batch_loss += weighted_loss

                # Track metrics
                epoch_metrics[task_id]['loss'] += loss.item() * len(labels)
                epoch_metrics[task_id]['correct'] += (logits.argmax(1) == labels).sum().item()
                epoch_metrics[task_id]['total'] += len(labels)

            # Backward
            batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()

        # Compute epoch averages
        summary = {}
        for tid, m in epoch_metrics.items():
            if m['total'] > 0:
                summary[tid] = {
                    'loss': m['loss'] / m['total'],
                    'accuracy': m['correct'] / m['total']
                }
        return summary

    def train(self, num_epochs, seed=42):
        """Full training loop."""
        history = []

        for epoch in range(1, num_epochs + 1):
            metrics = self.train_epoch(epoch, seed)
            metrics['epoch'] = epoch
            history.append(metrics)

            # Print summary
            print(f"Epoch {epoch}:")
            for tid, m in metrics.items():
                if tid != 'epoch':
                    print(f"  [{tid}] Loss={m['loss']:.4f}, Acc={m['accuracy']:.4f}")

        return history


# ===== Configuration for CST + AF experiments =====

def setup_cst_af_experiments(cache_root, cst_subjects, af_subjects):
    """
    Setup data managers for CST and AF experiments.

    CST: 4-way classification (face, hand, leg, trunk)
    AF: Two binary tasks (Broca/non-Broca, Wernicke/non-Wernicke)

    Args:
        cache_root: path to data cache directory
        cst_subjects: dict with 'train', 'val', 'test' subject lists for CST
        af_subjects: dict with 'train', 'val', 'test' subject lists for AF

    Returns:
        train_manager, val_manager, test_manager
    """
    task_configs = {
        'train': {
            'cst_4way': {
                'subjects': cst_subjects['train'],
                'num_classes': 4,
                'label_map': None  # face=0, hand=1, leg=2, trunk=3
            },
            'af_broca': {
                'subjects': af_subjects['train'],
                'num_classes': 2,
                'label_map': None  # Broca=1, non-Broca=0
            },
            'af_wernicke': {
                'subjects': af_subjects['train'],
                'num_classes': 2,
                'label_map': None  # Wernicke=1, non-Wernicke=0
            }
        },
        'val': {
            # Similar structure for validation
        },
        'test': {
            # Similar structure for test
        }
    }

    managers = {}
    for split in ['train', 'val', 'test']:
        manager = MultiTaskDataManager(cache_root, task_configs[split])
        manager.load_all()
        managers[split] = manager

    return managers['train'], managers['val'], managers['test']


if __name__ == '__main__':
    print("Multi-task training strategies ready!")
    print("\nSupported strategies:")
    print("1. Interleaved: Cycle through tasks each epoch")
    print("2. Mixed-batch: All tasks in each batch")
    print("\nRecommendation: Use Mixed-batch for better gradient diversity")
