"""
Training Script for EfficientIDS (MaxText-compatible)

Clean JAX/Flax training loop with Orbax checkpointing.
Compatible with JAX 0.6+ and TPU v6e.
"""

import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax.training import train_state
from pathlib import Path
import sys
from tqdm import tqdm
from absl import app, flags

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models.efficientids_model import EfficientIDSModel
from data.dataloader import create_dataloader, DataConfig
from configs.qwen_config import get_config
from metrics.metrics import comprehensive_evaluation

# Flags
FLAGS = flags.FLAGS
flags.DEFINE_string('config', 'qwen', 'Config name: qwen, debug')
flags.DEFINE_string('checkpoint_dir', None, 'Checkpoint directory (overrides config)')
flags.DEFINE_integer('max_steps', None, 'Max steps (overrides config)')


class TrainState(train_state.TrainState):
    """Extended train state with batch stats."""
    pass


def create_learning_rate_schedule(config):
    """Create learning rate schedule with warmup."""
    warmup_fn = optax.linear_schedule(
        init_value=0.0,
        end_value=config.learning_rate,
        transition_steps=config.warmup_steps,
    )
    
    decay_fn = optax.cosine_decay_schedule(
        init_value=config.learning_rate,
        decay_steps=config.max_steps - config.warmup_steps,
    )
    
    schedule = optax.join_schedules(
        schedules=[warmup_fn, decay_fn],
        boundaries=[config.warmup_steps],
    )
    
    return schedule


def create_train_state(rng, config, model):
    """Initialize training state."""
    # Dummy input for initialization
    dummy_ids = jnp.ones((config.batch_size, config.sequence_length), dtype=jnp.int32)
    dummy_labels = jnp.ones((config.batch_size, config.sequence_length), dtype=jnp.int32)
    dummy_weights = jnp.ones((config.batch_size, config.sequence_length), dtype=jnp.float32)
    
    # Initialize model
    variables = model.init(rng, dummy_ids, dummy_labels, dummy_weights, train=True)
    
    # Create optimizer
    lr_schedule = create_learning_rate_schedule(config)
    tx = optax.chain(
        optax.clip_by_global_norm(config.gradient_clip_norm),
        optax.adamw(
            learning_rate=lr_schedule,
            b1=config.adam_b1,
            b2=config.adam_b2,
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        ),
    )
    
    return TrainState.create(
        apply_fn=model.apply,
        params=variables['params'],
        tx=tx,
    )


@jax.jit
def train_step(state, batch):
    """Single training step."""
    def loss_fn(params):
        logits, loss = state.apply_fn(
            {'params': params},
            batch['ids'],
            batch['labels'],
            batch['weights'],
            train=True,
        )
        return loss, logits
    
    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, logits), grads = grad_fn(state.params)
    
    state = state.apply_gradients(grads=grads)
    
    metrics = {
        'loss': loss,
        'learning_rate': state.opt_state[1].hyperparams['learning_rate'],
    }
    
    return state, metrics


@jax.jit
def eval_step(state, batch):
    """Single evaluation step."""
    logits, loss = state.apply_fn(
        {'params': state.params},
        batch['ids'],
        batch['labels'],
        batch['weights'],
        train=False,
    )
    
    return logits, loss


def evaluate(state, eval_dataloader, config):
    """Run evaluation."""
    total_loss = 0.0
    num_batches = 0
    all_logits = []
    all_labels = []
    all_weights = []
    
    # Run through eval dataset
    for batch in eval_dataloader:
        logits, loss = eval_step(state, batch)
        
        total_loss += loss
        num_batches += 1
        
        all_logits.append(logits)
        all_labels.append(batch['labels'])
        all_weights.append(batch['weights'])
        
        # Limit eval batches for speed
        if num_batches >= 100:
            break
    
    avg_loss = total_loss / num_batches
    
    # Compute metrics
    logits = jnp.concatenate(all_logits, axis=0)
    labels = jnp.concatenate(all_labels, axis=0)
    weights = jnp.concatenate(all_weights, axis=0)
    
    metrics_results = comprehensive_evaluation(
        logits=logits,
        labels=labels,
        weights=weights,
        k_values=[5, 10],
    )
    
    # Average metrics across batch
    metrics = {'eval_loss': avg_loss}
    for key, value in metrics_results.items():
        metrics[f'eval_{key}'] = jnp.mean(value)
    
    return metrics


def train(config):
    """Main training loop."""
    print(f"🚀 Starting training with config: {config}")
    
    # Create model
    model = EfficientIDSModel(config.model)
    
    # Create dataloaders
    data_config = DataConfig(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        sequence_length=config.sequence_length,
    )
    
    train_dataloader = create_dataloader(data_config, split='train')
    eval_dataloader = create_dataloader(
        DataConfig(
            data_dir=config.data_dir,
            batch_size=config.eval_batch_size,
            sequence_length=config.sequence_length,
            shuffle=False,
        ),
        split='val'
    )
    
    # Initialize training state
    rng = jax.random.PRNGKey(42)
    state = create_train_state(rng, config, model)
    
    # Checkpoint manager
    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    checkpointer = ocp.PyTreeCheckpointer()
    
    # Training loop
    step = 0
    pbar = tqdm(total=config.max_steps, desc="Training")
    
    for batch in train_dataloader:
        # Training step
        state, metrics = train_step(state, batch)
        
        # Logging
        if step % config.log_every_steps == 0:
            pbar.set_postfix(metrics)
            print(f"\nStep {step}: loss={metrics['loss']:.4f}, lr={metrics['learning_rate']:.2e}")
        
        # Evaluation
        if step % config.eval_every_steps == 0 and step > 0:
            print(f"\n📊 Running evaluation at step {step}...")
            eval_metrics = evaluate(state, eval_dataloader, config)
            for key, value in eval_metrics.items():
                print(f"  {key}: {value:.4f}")
        
        # Checkpointing
        if step % config.checkpoint_every_steps == 0 and step > 0:
            print(f"\n💾 Saving checkpoint at step {step}...")
            checkpointer.save(
                checkpoint_dir / f"checkpoint_{step}",
                state,
            )
        
        step += 1
        pbar.update(1)
        
        if step >= config.max_steps:
            break
    
    # Final checkpoint
    print(f"\n✅ Training complete! Saving final checkpoint...")
    checkpointer.save(
        checkpoint_dir / f"checkpoint_final",
        state,
    )
    
    pbar.close()


def main(argv):
    """Entry point."""
    # Get config
    config = get_config(FLAGS.config)
    
    # Override with flags
    if FLAGS.checkpoint_dir:
        config.checkpoint_dir = FLAGS.checkpoint_dir
    if FLAGS.max_steps:
        config.max_steps = FLAGS.max_steps
    
    # Run training
    train(config)


if __name__ == "__main__":
    app.run(main)
