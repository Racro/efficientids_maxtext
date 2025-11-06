"""
MaxText-compatible Data Loader for MovieLens

Replaces SeqIO with native JAX/Flax data loading.
Compatible with JAX 0.6+ and grain (Google's new data loading library).
"""

import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path
import joblib
from typing import Dict, Iterator, Tuple
from dataclasses import dataclass


@dataclass
class DataConfig:
    """Data loading configuration."""
    data_dir: str = "./data/ml1m_processed/processed"
    batch_size: int = 16
    sequence_length: int = 128
    shuffle: bool = True
    seed: int = 42
    num_epochs: int = None  # None = infinite
    

class MovieLensDataset:
    """MovieLens dataset loader for MaxText."""
    
    def __init__(self, data_dir: str, split: str = 'train'):
        """
        Args:
            data_dir: Path to processed data
            split: 'train', 'val', or 'test'
        """
        self.data_dir = Path(data_dir)
        self.split = split
        
        # Load data
        self._load_data()
        
    def _load_data(self):
        """Load preprocessed MovieLens sequences."""
        # Load sequences
        sequences_file = self.data_dir / f"{self.split}_sequences.pkl"
        self.sequences = joblib.load(sequences_file)
        
        # Load metadata
        self.preprocessing_info = joblib.load(self.data_dir / "preprocessing_info.pkl")
        self.dataset_stats = joblib.load(self.data_dir / "dataset_stats.pkl")
        
        # Load clustering
        import pickle
        with open(self.data_dir / "clustering.pkl", 'rb') as f:
            self.cluster_assignments = pickle.load(f)
            self.cluster_indices = pickle.load(f)
            self.in_cluster_id = pickle.load(f)
            self.cluster_centers = pickle.load(f)
        
        # Load item embeddings
        self.item_embeddings = np.load(self.data_dir / "item_embeddings_metadata.npy")
        
        print(f"✅ Loaded {len(self.sequences)} {self.split} sequences")
        print(f"   Vocab size: {self.preprocessing_info['num_items']}")
        print(f"   Num clusters: {len(self.cluster_indices)}")
        
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        """Get a single example."""
        sequence = self.sequences[idx]
        
        # Pad/truncate to fixed length
        seq_len = len(sequence)
        max_len = 128  # Fixed for now, make configurable
        
        if seq_len < max_len:
            # Pad with zeros
            ids = np.pad(sequence, (0, max_len - seq_len), constant_values=0)
            weights = np.pad(np.ones(seq_len), (0, max_len - seq_len), constant_values=0)
        else:
            # Truncate
            ids = sequence[:max_len]
            weights = np.ones(max_len)
        
        # Labels are shifted by 1 (predict next item)
        labels = np.roll(ids, -1)
        labels[-1] = 0  # Last position has no label
        weights[-1] = 0  # Don't predict last position
        
        return {
            'ids': ids.astype(np.int32),
            'labels': labels.astype(np.int32),
            'weights': weights.astype(np.float32),
        }


def create_dataloader(
    config: DataConfig,
    split: str = 'train',
) -> Iterator[Dict[str, jnp.ndarray]]:
    """Create a batched data iterator.
    
    Args:
        config: Data configuration
        split: 'train', 'val', or 'test'
        
    Yields:
        Batches of {'ids', 'labels', 'weights'}
    """
    dataset = MovieLensDataset(config.data_dir, split=split)
    
    indices = np.arange(len(dataset))
    rng = np.random.RandomState(config.seed)
    
    epoch = 0
    while config.num_epochs is None or epoch < config.num_epochs:
        if config.shuffle:
            rng.shuffle(indices)
        
        # Batch data
        for i in range(0, len(indices), config.batch_size):
            batch_indices = indices[i:i + config.batch_size]
            
            # Skip incomplete batches
            if len(batch_indices) < config.batch_size:
                continue
            
            # Collect batch
            batch = {
                'ids': [],
                'labels': [],
                'weights': [],
            }
            
            for idx in batch_indices:
                example = dataset[idx]
                batch['ids'].append(example['ids'])
                batch['labels'].append(example['labels'])
                batch['weights'].append(example['weights'])
            
            # Stack and convert to JAX arrays
            yield {
                'ids': jnp.array(batch['ids'], dtype=jnp.int32),
                'labels': jnp.array(batch['labels'], dtype=jnp.int32),
                'weights': jnp.array(batch['weights'], dtype=jnp.float32),
            }
        
        epoch += 1


def get_dataset_info(data_dir: str) -> Dict:
    """Get dataset metadata without loading sequences."""
    data_dir = Path(data_dir)
    
    preprocessing_info = joblib.load(data_dir / "preprocessing_info.pkl")
    dataset_stats = joblib.load(data_dir / "dataset_stats.pkl")
    
    return {
        'num_items': preprocessing_info['num_items'],
        'num_users': preprocessing_info.get('num_users', 0),
        'train_size': dataset_stats.get('train_sequences', 0),
        'val_size': dataset_stats.get('val_sequences', 0),
        'test_size': dataset_stats.get('test_sequences', 0),
        'num_clusters': len(joblib.load(data_dir / "clustering.pkl")[1]),  # cluster_indices
    }


# Example usage
if __name__ == "__main__":
    # Test dataloader
    config = DataConfig(
        data_dir="./data/ml1m_processed/processed",
        batch_size=8,
        sequence_length=128,
    )
    
    dataloader = create_dataloader(config, split='train')
    
    # Get first batch
    batch = next(dataloader)
    print(f"Batch shapes:")
    print(f"  ids: {batch['ids'].shape}")
    print(f"  labels: {batch['labels'].shape}")
    print(f"  weights: {batch['weights'].shape}")
    print(f"\nFirst sequence IDs: {batch['ids'][0][:20]}")
