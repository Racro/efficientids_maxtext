"""
EfficientIDS Model in Flax (MaxText-compatible)

Simpler, cleaner implementation than PAXml version.
Compatible with JAX 0.6+ and Flax 0.10+.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Model configuration."""
    # Vocabulary
    item_vocab_size: int = 3261  # 0=padding, 1-3260=items
    
    # Architecture
    item_embedding_size: int = 384
    model_dims: int = 896  # Qwen 0.6B hidden size
    num_layers: int = 28
    num_heads: int = 16
    mlp_dim: int = 4864
    
    # Hierarchical softmax
    num_clusters: int = 100
    use_hierarchical: bool = True
    
    # Training
    dropout_rate: float = 0.1
    max_sequence_length: int = 128
    
    # Item embedding initialization
    pretrained_embeddings: Optional[jnp.ndarray] = None
    

class ItemEmbedding(nn.Module):
    """Item embedding layer with optional pretraining."""
    
    vocab_size: int
    embedding_size: int
    pretrained_embeddings: Optional[jnp.ndarray] = None
    
    @nn.compact
    def __call__(self, item_ids: jnp.ndarray) -> jnp.ndarray:
        """
        Args:
            item_ids: [batch, seq_len] - Item IDs
            
        Returns:
            [batch, seq_len, embedding_size] - Item embeddings
        """
        # Initialize embeddings (random or pretrained)
        if self.pretrained_embeddings is not None:
            # Use pretrained embeddings
            embeddings = self.param(
                'embedding',
                lambda rng, shape: self.pretrained_embeddings,
                (self.vocab_size, self.embedding_size)
            )
        else:
            # Random initialization
            embeddings = nn.Embed(
                num_embeddings=self.vocab_size,
                features=self.embedding_size,
                name='embedding'
            )(item_ids)
            return embeddings
        
        # Lookup
        return embeddings[item_ids]


class EmbeddingAdapter(nn.Module):
    """Projects item embeddings to model dimensions."""
    
    model_dims: int
    mlp_hidden_dims: int = 1536
    
    @nn.compact
    def __call__(self, embeddings: jnp.ndarray, train: bool = True) -> jnp.ndarray:
        """
        Args:
            embeddings: [batch, seq_len, embedding_size]
            
        Returns:
            [batch, seq_len, model_dims]
        """
        # 2-layer MLP
        x = nn.Dense(self.mlp_hidden_dims, name='dense1')(embeddings)
        x = nn.gelu(x)
        x = nn.Dense(self.model_dims, name='dense2')(x)
        return x


class HierarchicalSoftmax(nn.Module):
    """Two-stage hierarchical softmax for efficient prediction."""
    
    model_dims: int
    num_clusters: int
    vocab_size: int
    cluster_assignments: jnp.ndarray  # [vocab_size] - item -> cluster mapping
    
    @nn.compact
    def __call__(
        self,
        hidden_states: jnp.ndarray,  # [batch, seq_len, model_dims]
        labels: Optional[jnp.ndarray] = None,  # [batch, seq_len]
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        """
        Two-stage prediction:
        1. Predict cluster (100 classes)
        2. Predict item within cluster (~32 classes)
        
        Returns:
            logits: [batch, seq_len, vocab_size] (for inference)
            loss: scalar (if labels provided)
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Stage 1: Cluster prediction
        cluster_logits = nn.Dense(self.num_clusters, name='cluster_head')(hidden_states)
        # [batch, seq_len, num_clusters]
        
        if labels is not None:
            # Training: compute loss on specific cluster
            target_clusters = self.cluster_assignments[labels]  # [batch, seq_len]
            
            # Cluster loss
            cluster_loss = optax.softmax_cross_entropy_with_integer_labels(
                cluster_logits, target_clusters
            )
            
            # Stage 2: Item-within-cluster prediction
            # For efficiency, only compute for target cluster
            # In practice, we compute for all clusters and select
            item_logits = nn.Dense(self.vocab_size, name='item_head')(hidden_states)
            # [batch, seq_len, vocab_size]
            
            # Item loss (only within correct cluster)
            item_loss = optax.softmax_cross_entropy_with_integer_labels(
                item_logits, labels
            )
            
            # Combined loss
            total_loss = cluster_loss + item_loss
            
            return item_logits, total_loss
        else:
            # Inference: full prediction
            item_logits = nn.Dense(self.vocab_size, name='item_head')(hidden_states)
            return item_logits, None


class TransformerBlock(nn.Module):
    """Single transformer block."""
    
    model_dims: int
    num_heads: int
    mlp_dim: int
    dropout_rate: float = 0.1
    
    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: Optional[jnp.ndarray] = None, train: bool = True) -> jnp.ndarray:
        """
        Args:
            x: [batch, seq_len, model_dims]
            mask: [batch, seq_len] - attention mask
            
        Returns:
            [batch, seq_len, model_dims]
        """
        # Self-attention
        attn_output = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=self.model_dims,
            dropout_rate=self.dropout_rate,
            deterministic=not train,
        )(x, mask=mask)
        
        # Add & norm
        x = nn.LayerNorm()(x + attn_output)
        
        # MLP
        mlp_output = nn.Dense(self.mlp_dim)(x)
        mlp_output = nn.gelu(mlp_output)
        mlp_output = nn.Dropout(rate=self.dropout_rate, deterministic=not train)(mlp_output)
        mlp_output = nn.Dense(self.model_dims)(mlp_output)
        
        # Add & norm
        x = nn.LayerNorm()(x + mlp_output)
        
        return x


class EfficientIDSModel(nn.Module):
    """Full EfficientIDS model."""
    
    config: ModelConfig
    
    @nn.compact
    def __call__(
        self,
        item_ids: jnp.ndarray,  # [batch, seq_len]
        labels: Optional[jnp.ndarray] = None,  # [batch, seq_len]
        weights: Optional[jnp.ndarray] = None,  # [batch, seq_len]
        train: bool = True,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        """
        Forward pass.
        
        Returns:
            logits: [batch, seq_len, vocab_size]
            loss: scalar (if labels provided)
        """
        # 1. Item embeddings
        embeddings = ItemEmbedding(
            vocab_size=self.config.item_vocab_size,
            embedding_size=self.config.item_embedding_size,
            pretrained_embeddings=self.config.pretrained_embeddings,
        )(item_ids)
        # [batch, seq_len, embedding_size]
        
        # 2. Project to model dimensions
        hidden_states = EmbeddingAdapter(
            model_dims=self.config.model_dims,
        )(embeddings, train=train)
        # [batch, seq_len, model_dims]
        
        # 3. Transformer layers
        for i in range(self.config.num_layers):
            hidden_states = TransformerBlock(
                model_dims=self.config.model_dims,
                num_heads=self.config.num_heads,
                mlp_dim=self.config.mlp_dim,
                dropout_rate=self.config.dropout_rate,
            )(hidden_states, mask=None, train=train)
        
        # 4. Output head (hierarchical or full softmax)
        if self.config.use_hierarchical:
            # Load cluster assignments (should be passed in config)
            # For now, simplified - full softmax
            logits = nn.Dense(self.config.item_vocab_size, name='output_head')(hidden_states)
        else:
            logits = nn.Dense(self.config.item_vocab_size, name='output_head')(hidden_states)
        
        # 5. Compute loss if labels provided
        if labels is not None and weights is not None:
            # Cross-entropy loss
            loss_per_position = optax.softmax_cross_entropy_with_integer_labels(
                logits, labels
            )
            # Weighted loss
            loss = jnp.sum(loss_per_position * weights) / jnp.maximum(jnp.sum(weights), 1.0)
            return logits, loss
        else:
            return logits, None


# Example usage
if __name__ == "__main__":
    # Test model
    config = ModelConfig(
        item_vocab_size=3261,
        num_layers=4,  # Small for testing
    )
    
    model = EfficientIDSModel(config)
    
    # Dummy input
    rng = jax.random.PRNGKey(0)
    item_ids = jax.random.randint(rng, (2, 128), 1, 3261)
    labels = jax.random.randint(rng, (2, 128), 1, 3261)
    weights = jnp.ones((2, 128))
    
    # Initialize
    variables = model.init(rng, item_ids, labels, weights, train=False)
    
    # Forward pass
    logits, loss = model.apply(variables, item_ids, labels, weights, train=False)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss}")
