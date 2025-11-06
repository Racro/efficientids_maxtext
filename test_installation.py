#!/usr/bin/env python3
"""
Quick installation test for EfficientIDS MaxText

Run this to verify everything is set up correctly.
"""

import sys
from pathlib import Path

def test_imports():
    """Test that all required packages are installed."""
    print("🔍 Testing imports...")
    
    try:
        import jax
        print(f"  ✅ JAX {jax.__version__}")
        
        if jax.__version__ < '0.6.0':
            print(f"  ⚠️  JAX version {jax.__version__} < 0.6.0 (upgrade recommended)")
        
        print(f"  ✅ JAX devices: {jax.devices()}")
        
    except ImportError as e:
        print(f"  ❌ JAX not found: {e}")
        return False
    
    try:
        import flax
        print(f"  ✅ Flax {flax.__version__}")
    except ImportError as e:
        print(f"  ❌ Flax not found: {e}")
        return False
    
    try:
        import optax
        print(f"  ✅ Optax {optax.__version__}")
    except ImportError as e:
        print(f"  ❌ Optax not found: {e}")
        return False
    
    try:
        import orbax.checkpoint as ocp
        print(f"  ✅ Orbax checkpoint")
    except ImportError as e:
        print(f"  ❌ Orbax not found: {e}")
        return False
    
    # Optional but recommended
    try:
        import numpy as np
        import pandas as pd
        import sklearn
        print(f"  ✅ Data processing libraries (numpy, pandas, sklearn)")
    except ImportError as e:
        print(f"  ⚠️  Some data processing libraries missing: {e}")
    
    return True


def test_model():
    """Test that model can be instantiated."""
    print("\n🧠 Testing model...")
    
    try:
        from models.efficientids_model import EfficientIDSModel, ModelConfig
        import jax
        import jax.numpy as jnp
        
        # Create small model
        config = ModelConfig(
            item_vocab_size=100,
            item_embedding_size=64,
            model_dims=128,
            num_layers=2,
            num_heads=4,
            mlp_dim=256,
        )
        
        model = EfficientIDSModel(config)
        
        # Test initialization
        rng = jax.random.PRNGKey(0)
        dummy_ids = jnp.ones((2, 10), dtype=jnp.int32)
        dummy_labels = jnp.ones((2, 10), dtype=jnp.int32)
        dummy_weights = jnp.ones((2, 10), dtype=jnp.float32)
        
        variables = model.init(rng, dummy_ids, dummy_labels, dummy_weights, train=False)
        
        print(f"  ✅ Model initialized successfully")
        print(f"  ✅ Parameters: {sum(x.size for x in jax.tree_util.tree_leaves(variables['params']))}")
        
        # Test forward pass
        logits, loss = model.apply(variables, dummy_ids, dummy_labels, dummy_weights, train=False)
        print(f"  ✅ Forward pass successful")
        print(f"     Logits shape: {logits.shape}")
        print(f"     Loss: {loss:.4f}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Model test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dataloader():
    """Test data loader (if data exists)."""
    print("\n📊 Testing data loader...")
    
    data_dir = Path("./data/ml1m_processed/processed")
    
    if not data_dir.exists():
        print(f"  ⚠️  Data directory not found: {data_dir}")
        print(f"     Run: python data/process_movielens.py --output_dir ./data/ml1m_processed")
        return None
    
    try:
        from data.dataloader import create_dataloader, DataConfig
        
        config = DataConfig(
            data_dir=str(data_dir),
            batch_size=4,
            shuffle=False,
        )
        
        dataloader = create_dataloader(config, split='train')
        batch = next(dataloader)
        
        print(f"  ✅ Data loader working")
        print(f"     Batch shapes:")
        print(f"       ids: {batch['ids'].shape}")
        print(f"       labels: {batch['labels'].shape}")
        print(f"       weights: {batch['weights'].shape}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Data loader test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests."""
    print("=" * 60)
    print("EfficientIDS MaxText - Installation Test")
    print("=" * 60)
    
    results = []
    
    # Test imports
    results.append(("Imports", test_imports()))
    
    # Test model
    results.append(("Model", test_model()))
    
    # Test dataloader
    dataloader_result = test_dataloader()
    if dataloader_result is not None:
        results.append(("Data Loader", dataloader_result))
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    
    for name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"  {status:10} {name}")
    
    all_passed = all(r for r in results if r[1] is not None)
    
    if all_passed:
        print("\n🎉 All tests passed! Ready to train.")
        print("\nNext steps:")
        print("  1. Process data: python data/process_movielens.py --output_dir ./data/ml1m_processed")
        print("  2. Quick test: python scripts/train.py --config debug --max_steps 10")
        print("  3. Full training: python scripts/train.py --config qwen")
        return 0
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
        print("\nCommon fixes:")
        print("  - Install dependencies: pip install -r requirements.txt")
        print("  - Upgrade JAX: pip install --upgrade 'jax[tpu]>=0.6.0'")
        return 1


if __name__ == "__main__":
    sys.exit(main())
