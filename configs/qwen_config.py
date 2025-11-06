"""
Training Configuration for EfficientIDS

Clean Python dataclass config (no Fiddle!).
Compatible with JAX 0.6+ and TPU v6e.
"""

from dataclasses import dataclass
from typing import Optional

# Import from parent package (works when running as a module)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.efficientids_model import ModelConfig


@dataclass
class Qwen06BConfig:
    """Qwen 0.6B model configuration for MovieLens-1M."""
    
    # ==================== MODEL ====================
    model: ModelConfig = ModelConfig(
        item_vocab_size=3261,
        item_embedding_size=384,
        model_dims=896,  # Qwen 0.6B
        num_layers=28,
        num_heads=16,
        mlp_dim=4864,
        num_clusters=100,
        use_hierarchical=True,
        dropout_rate=0.1,
        max_sequence_length=128,
    )
    
    # ==================== DATA ====================
    data_dir: str = "./data/ml1m_processed/processed"
    batch_size: int = 16
    eval_batch_size: int = 16
    sequence_length: int = 128
    shuffle: bool = True
    
    # ==================== TRAINING ====================
    num_epochs: int = 28  # ~7000 steps / 252 steps_per_epoch
    max_steps: int = 7000
    warmup_steps: int = 700  # 10% warmup
    
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    gradient_clip_norm: float = 1.0
    
    # ==================== OPTIMIZER ====================
    optimizer: str = 'adamw'
    adam_b1: float = 0.9
    adam_b2: float = 0.999
    adam_eps: float = 1e-8
    
    # ==================== HARDWARE ====================
    # TPU configuration
    mesh_shape: tuple = (1, 4, 1)  # (data, fsdp, tensor)
    # For single TPU v4-8: (1, 4, 1)
    # For TPU v6e-8: (1, 8, 1)
    
    # ==================== CHECKPOINTING ====================
    checkpoint_dir: str = "./checkpoints"
    checkpoint_every_steps: int = 500
    keep_n_checkpoints: int = 5
    
    # ==================== LOGGING ====================
    log_every_steps: int = 10
    eval_every_steps: int = 250
    tensorboard_dir: str = "./logs/tensorboard"
    
    # ==================== EVALUATION ====================
    eval_metrics: list = None
    
    def __post_init__(self):
        """Post-initialization setup."""
        if self.eval_metrics is None:
            self.eval_metrics = ['accuracy@10', 'map@10', 'recall@10', 'mrr@10', 'ndcg@10']


@dataclass
class DebugConfig:
    """Fast debug configuration for testing."""
    
    model: ModelConfig = ModelConfig(
        item_vocab_size=3261,
        item_embedding_size=128,  # Smaller
        model_dims=256,  # Smaller
        num_layers=2,  # Smaller
        num_heads=4,
        mlp_dim=512,
        num_clusters=100,
        use_hierarchical=False,  # Simpler
        dropout_rate=0.0,
        max_sequence_length=128,
    )
    
    # Data
    data_dir: str = "./data/ml1m_processed/processed"
    batch_size: int = 4
    eval_batch_size: int = 4
    
    # Training
    max_steps: int = 100
    warmup_steps: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    
    # Hardware
    mesh_shape: tuple = (1, 1, 1)  # Single device
    
    # Logging
    checkpoint_dir: str = "./checkpoints_debug"
    checkpoint_every_steps: int = 50
    log_every_steps: int = 5
    eval_every_steps: int = 50
    
    eval_metrics: list = None
    
    def __post_init__(self):
        if self.eval_metrics is None:
            self.eval_metrics = ['accuracy@10']


# Default config
def get_config(config_name: str = 'qwen'):
    """Get configuration by name."""
    configs = {
        'qwen': Qwen06BConfig(),
        'debug': DebugConfig(),
    }
    return configs.get(config_name, Qwen06BConfig())
