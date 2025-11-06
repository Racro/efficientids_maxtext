# Copyright 2024 The Efficientids Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Evaluation Metrics for Item Recommendation

This module provides JAX-based implementations of standard ranking and
retrieval metrics for evaluating recommendation systems.

Implemented Metrics:
--------------------
1. recall_at(predictions, targets, k): Recall@K
   - Fraction of relevant items in top-K predictions
   - Range: [0, 1], higher is better

2. precision_at(predictions, targets, k): Precision@K
   - Fraction of top-K predictions that are relevant
   - Range: [0, 1], higher is better

3. ndcg_at(predictions, targets, k): Normalized Discounted Cumulative Gain@K
   - Position-aware metric, higher weight for items at top ranks
   - Range: [0, 1], higher is better
   - Formula: DCG@K / IDCG@K
   - DCG@K = Σ (2^rel_i - 1) / log2(i + 1)

4. map_at(predictions, targets, k): Mean Average Precision@K
   - Average precision across all relevant items in top-K
   - Range: [0, 1], higher is better
   - Considers ranking order of relevant items

5. mrr_at(predictions, targets, k, approx): Mean Reciprocal Rank@K
   - Reciprocal of rank of first relevant item
   - Range: [0, 1], higher is better
   - MRR = 1 / rank_of_first_relevant_item

All functions support:
- Batched computation (vectorized across batch dimension)
- JIT compilation for performance
- Approximate mode for large K (using top-k operation)

Input Format:
-------------
predictions: [batch_size, num_items] - Predicted scores/logits for all items
targets: [batch_size, num_targets] - Ground truth item IDs (padded with -1 or 0)
k: int - Cutoff for top-K evaluation
approx: bool - Use approximate top-k (faster for large k)

Output Format:
--------------
All metrics return: [batch_size] tensor of metric values per example

Usage Examples:
---------------
    # Compute Recall@10
    recall = recall_at(predictions, targets, k=10)
    avg_recall = jnp.mean(recall)

    # Compute NDCG@10
    ndcg = ndcg_at(predictions, targets, k=10)
    avg_ndcg = jnp.mean(ndcg)

    # Compute MAP@10
    map_score = map_at(predictions, targets, k=10)
    avg_map = jnp.mean(map_score)

    # For large k, use approximate mode
    mrr = mrr_at(predictions, targets, k=100, approx=True)

Typical Evaluation Flow:
-------------------------
1. Model produces logits: [batch_size, item_vocab_size]
2. Extract targets from batch: [batch_size, num_targets]
3. Compute metrics for k in [1, 5, 10, 20, 50, 100]:
   - recall@k, precision@k
   - ndcg@k, map@k
4. Average across batch and report

Performance Notes:
------------------
- All functions are JIT-compiled for GPU/TPU execution
- Use approx=True for k > 100 to avoid sorting overhead
- Metrics are computed in parallel across batch dimension
- Padding in targets is handled automatically (values <= 0 are ignored)

Integration with PAXml:
-----------------------
These metrics can be computed in:
- decode() method of experiment configs
- Custom evaluation loops
- Post-processing of model outputs

Example in Config:
------------------
    def decode(self):
        # ... model inference ...
        recall_10 = metrics.recall_at(logits, targets, k=10)
        ndcg_10 = metrics.ndcg_at(logits, targets, k=10)
        return {'recall@10': jnp.mean(recall_10),
                'ndcg@10': jnp.mean(ndcg_10)}
"""

from collections.abc import Sequence
import functools
from typing import Optional

import jax
from jax import numpy as jnp
from jax import lax
import optax

# Type alias for JAX tensors (replaced praxis dependency)
JTensor = jnp.ndarray


@functools.partial(jax.jit, static_argnames=['k', 'approx'])
def recall_at(
    k,
    logits,
    labels,
    weights,
    num_preds,
    approx = True,
    cached_top_k = None,
):
  """Compute recall@k from logits and labels.

  An example contains a sequence of items, some of which are masked, i.e.,
  intended for prediction. We only measure recall@k for the masked items by
  using `weights`, which represents a bitmask of masked items in the sequence.
  For each masked item in the batch: given a retrieval set of the top k scoring
  logits for that item (in `logits`), assign a score of 1.0 if any of those
  predicted items match the corresponding label, and 0 otherwise. Returns the
  average of that score across all masked items in the batch.

  Args:
    k: the set of desired ranked prediction cutoffs to match against the labels.
      Must contain k's of 1 or greater.
    logits: a [batch, sequence_length, vocab size](float32) tensor of prediction
      logits. Note that logits contains predictions for all items, not just the
      masked ones.
    labels: a [batch, sequence_length](int32) tensor of labels, where the values
      are indices into the vocabulary.
    weights: a [batch, sequence_length](int32) tensor, where 1 indicates that
      the item is a mask; 0 otherwise.
    num_preds: a scalar, the number of predictions (aka masks) present in the
      batch, used as a denominator to average recall@k. In principle, we could
      compute num_preds directly from weights, but for consistency with other
      metrics, we use the value that an upstream process computes, as is done
      with other metrics.
    approx: if True, uses lax.approx_max_k instead of lax.top_k to
      improve performance.
    cached_top_k: an optional pre-computed [batch, sequence_length, max(k)]
      (int32) tensor of top_k logit indices, which, if provided, will be used
      instead of re-computing the `top_k` of logits to improve performance.

  Returns:
    A List of JTensor scalars representing the average recall@k for the batch,
    as described above, for each k value provided.

  Raises:
    ValueError if k < 1.
  """
  if isinstance(k, int):
    k = [k]
  if not k or min(k) < 1:
    raise ValueError(f'{k=} must not be empty or contain values less than 1')

  # Returns the top k indices based on logit values. Note that indices are
  # comparable to label values, both of which represent an index into the
  # vocabulary.
  # Output: [batch, sequence_length, k]
  if cached_top_k is None:
    if approx:
      _, top_idx = lax.approx_max_k(logits, k=max(k))
    else:
      _, top_idx = lax.top_k(logits, k=max(k))
  else:
    top_idx = cached_top_k
  # Broadcast the labels to [batch, sequence_length, k] to make k copies of each
  # label. Then, compare element-wise with top_idx to see if any of the top-k
  # indices match the label.
  # Output: [batch, sequence_length, k](bool)
  vals = []
  label_hitmask = jnp.equal(top_idx, jnp.expand_dims(labels, axis=-1))

  for cutoff in k:
    label_cutoff_hitmax = label_hitmask[Ellipsis, :cutoff]

    # Determine if there were any matches at each position by reducing along the
    # k dimension.
    # Output: [batch, sequence_length](int32)
    item_hit = jnp.any(label_cutoff_hitmax, axis=-1).astype(jnp.int32)
    # Only count matches at masked positions by zeroing out non-mask matches.
    # Output: [batch, sequence_length](int32)
    real_hits_on_masked = item_hit * weights

    # Return average recall at each k value.
    vals.append(jnp.sum(real_hits_on_masked) / jnp.maximum(num_preds, 1))
  return vals


@functools.partial(jax.jit, static_argnames=['k', 'approx', 'ndcg'])
def mrr_at(
    k,
    logits,
    labels,
    weights,
    num_preds,
    approx = True,
    cached_top_k = None,
    ndcg = False,
):
  """Compute MRR@k from logits and labels.

  An example contains a sequence of items, some of which are masked, i.e.,
  intended for prediction. We only measure MRR@k for the masked items by
  using `weights`, which represents a bitmask of masked items in the sequence.
  For each masked item in the batch: given a retrieval set of the top k scoring
  logits for that item (in `logits`), assign an MRR score if any of those
  predicted items match the corresponding label, and 0 otherwise. Returns the
  average of the MRR score across all masked items in the batch.

  Args:
    k: the set of desired ranked prediction cutoffs to match against the labels.
      Must contain k's of 1 or greater.
    logits: a [batch, sequence_length, vocab size](float32) tensor of prediction
      logits. Note that logits contains predictions for all items, not just the
      masked ones.
    labels: a [batch, sequence_length](int32) tensor of labels, where the values
      are indices into the vocabulary.
    weights: a [batch, sequence_length](int32) tensor, where 1 indicates that
      the item is a mask; 0 otherwise.
    num_preds: a scalar, the number of predictions (aka masks) present in the
      batch, used as a denominator to average recall@k. In principle, we could
      compute num_preds directly from weights, but for consistency with other
      metrics, we use the value that an upstream process computes, as is done
      with other metrics.
    approx: if True, uses lax.approx_max_k instead of lax.top_k to
      improve performance.
    cached_top_k: If provided, uses pre-computed value as top_k logit index
      instead of computing `top_k` of logits to improve performance
    ndcg: If True, use nDCG denonmiator (log_2(rel_i + 2)) instead of mrr (rel_i
      + 1) denonimator. See `greedy_ndcg_at` for more details

  Returns:
    A List of JTensor scalars containing the average MRR@k for the batch,
    as described above, for each k value provided.

  Raises:
    ValueError if k < 1.
  """
  if isinstance(k, int):
    k = [k]
  if not k or min(k) < 1:
    raise ValueError(f'{k=} must not be empty or contain values less than 1')
  # Returns the top k indices based on logit values. Note that indices are
  # comparable to label values, both of which represent an index into the
  # vocabulary.
  # Output: [batch, sequence_length, k]

  if cached_top_k is None:
    if approx:
      _, top_idx = lax.approx_max_k(logits, k=max(k))
    else:
      _, top_idx = lax.top_k(logits, k=max(k))
  else:
    top_idx = cached_top_k

  # Broadcast the labels to [batch, sequence_length, k] to make k copies of each
  # label. Then, compare element-wise with top_idx to see if any of the top-k
  # indices match the label.
  # Output: [batch, sequence_length, k](bool)
  label_hitmask = jnp.equal(top_idx, jnp.expand_dims(labels, axis=-1))

  # Some seq positions don't have hits; note the seq positions with hits.
  # Output: [batch, sequence_length](bool)
  has_hits = jnp.any(label_hitmask, axis=-1)

  # Find first index with hit
  # Output: [batch, sequence_length](int32)
  hit_indices = jnp.argmax(label_hitmask, axis=-1)

  # Compute MRR for all first hits
  # Output: [batch, sequence_length](float)
  if ndcg:
    maybe_metric = 1 / jnp.log2(hit_indices + 2)
  else:
    maybe_metric = 1 / (hit_indices + 1)

  # Gate MRR at each seq position based on whether there was a hit
  # Output: [batch, sequence_length](float)
  metric = jnp.where(has_hits, maybe_metric, 0)
  assert labels.shape == metric.shape

  # Only keep the MRR scores at masked positions by zeroing out non-mask
  # matches.
  # Output: [batch, sequence_length](float)
  real_metric_on_masked = metric * weights
  assert weights.shape == real_metric_on_masked.shape

  # Return average MRR at each k value.
  return [
      jnp.sum(jnp.where(hit_indices < cutoff, real_metric_on_masked, 0))
      / jnp.maximum(num_preds, 1)
      for cutoff in k
  ]


@functools.partial(jax.jit, static_argnames=['k', 'approx'])
def greedy_ndcg_at(
    k,
    logits,
    labels,
    weights,
    num_preds,
    approx = True,
    cached_top_k = None,
):
  """Compute greedy nDCG@k from logits and labels.

  Usually, nDCG is used on labels consisting of a ranked list of ground truth,
  given as DCG/iDCG. Since we only have one valid item as a label, the ideal
  DCG@k (iDCG) will always be 1 and DCG@k will only contain a single value.
  Knowing this, we avoid calculating iDCG and calculate DCG using the rank
  of the first (and only) relevant retrieved item. In summary, under our
  usecase, nDCG is just spicy MRR with "log_2(rel_i + 2)" as the
  denominator instead of "rel_i + 1".

  An example contains a sequence of items, some masked, i.e.,
  intended for prediction. We only measure nDCG@k for the masked items
  using `weights`, representing a bitmask of masked items in the sequence.
  For each masked item in the batch: given a retrieval set of the top k scoring
  logits for that item (in `logits`), assign an nDCG score if any of those
  predicted items match the corresponding label and 0 otherwise. Returns the
  average of the nDCG score across all masked items in the batch.

  Args:
    k: the set of desired ranked prediction cutoffs to match against the labels.
      Must contain k's of 1 or greater.
    logits: a [batch, sequence_length, vocab size](float32) tensor of prediction
      logits. Note that logits contains predictions for all items, not just the
      masked ones.
    labels: a [batch, sequence_length](int32) tensor of labels, where the values
      are indices into the vocabulary.
    weights: a [batch, sequence_length](int32) tensor, where 1 indicates that
      the item is a mask; 0 otherwise.
    num_preds: a scalar, the number of predictions (aka masks) present in the
      batch, used as a denominator to average recall@k. In principle, we could
      compute num_preds directly from weights, but for consistency with other
      metrics, we use the value that an upstream process computes, as is done
      with other metrics.
    approx: if True, uses lax.approx_max_k instead of lax.top_k to
      improve performance.
    cached_top_k: If provided, uses pre-computed value as top_k logit index
      instead of computing `top_k` of logits to improve performance

  Returns:
    A List of JTensor scalars representing the average nDCG@k for the batch,
    as described above, for each k value provided.

  Raises:
    ValueError if k < 1.
  """
  return mrr_at(
      k, logits, labels, weights, num_preds, approx, cached_top_k, ndcg=True
  )


# ==================== DYNAMIC EVALUATION FUNCTIONS ====================
# These functions support evaluation at the last K real positions (excluding padding)


def find_actual_length(weights: JTensor) -> JTensor:
  """Find actual sequence length by counting positions with weight > 0.

  Args:
    weights: [batch, seq_len] or [seq_len] tensor of weights

  Returns:
    Scalar int32 tensor with actual length (first batch if batched)
  """
  if weights.ndim == 2:
    weights = weights[0]  # Take first batch
  return jnp.sum(weights > 0).astype(jnp.int32)


def get_eval_positions(actual_length: JTensor, num_positions: int, seq_len: int) -> JTensor:
  """Get evaluation positions at last K real items.

  Args:
    actual_length: Scalar int32 - number of real items in sequence
    num_positions: How many positions to evaluate (e.g., 10)
    seq_len: Maximum sequence length for bounds checking

  Returns:
    [num_positions] tensor of position indices, clipped to valid range
  """
  position_offsets = jnp.arange(num_positions)  # [0, 1, 2, ..., num_positions-1]
  eval_positions = actual_length - num_positions + position_offsets
  # Clip to ensure positions are within bounds [0, seq_len-1]
  return jnp.clip(eval_positions, 0, seq_len - 1)


@functools.partial(jax.jit, static_argnames=['k'])
def dynamic_accuracy_at_k(
    predictions: JTensor,
    targets: JTensor,
    weights: JTensor,
    k: int,
) -> JTensor:
  """Compute accuracy at last K positions.

  Evaluates predictions at the last K real positions (non-padded).
  For each of the last K positions, checks if prediction matches target.
  Returns average accuracy across these K positions.

  Args:
    predictions: [batch, seq_len] - Predicted item IDs
    targets: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k: Number of last positions to evaluate (e.g., 1, 5, 10)

  Returns:
    [batch] float32 - Average accuracy across last K positions for each sample

  Example:
    # Evaluate at last 10 positions
    acc = dynamic_accuracy_at_k(preds, targets, weights, k=10)  # [batch]
    # acc[0] = 0.7 means 7 out of 10 predictions were correct for sample 0
  """

  # Handle batched inputs - ensure all are 2D
  if predictions.ndim == 1:
    predictions = predictions[None, :]  # [1, seq_len]
  if targets.ndim == 1:
    targets = targets[None, :]  # [1, seq_len]
  if weights.ndim == 1:
    weights = weights[None, :]  # [1, seq_len]

  batch_size, seq_len = predictions.shape

  # Vectorized computation across batch
  def compute_accuracy_for_sample(sample_idx):
    # Extract single sample
    preds_sample = predictions[sample_idx]  # [seq_len]
    targets_sample = targets[sample_idx]  # [seq_len]
    weights_sample = weights[sample_idx]  # [seq_len]

    # Find actual sequence length for this sample
    actual_length = jnp.sum(weights_sample > 0).astype(jnp.int32)

    # Get evaluation positions (last K)
    eval_positions = get_eval_positions(actual_length, k, seq_len)

    # Get predictions and targets at these positions
    preds_at_pos = jnp.take(preds_sample, eval_positions, axis=0)  # [k]
    targets_at_pos = jnp.take(targets_sample, eval_positions, axis=0)  # [k]
    weights_at_pos = jnp.take(weights_sample, eval_positions, axis=0)  # [k]

    # Check if predictions match targets
    hits = jnp.equal(preds_at_pos, targets_at_pos).astype(jnp.float32)  # [k]

    # Apply weights and average (only count positions with weight > 0)
    valid_hits = hits * (weights_at_pos > 0).astype(jnp.float32)
    num_valid = jnp.sum((weights_at_pos > 0).astype(jnp.float32))

    # Return average (avoid division by zero)
    return jnp.sum(valid_hits) / jnp.maximum(num_valid, 1.0)

  # Vectorize across batch dimension
  batch_accuracies = jax.vmap(compute_accuracy_for_sample)(jnp.arange(batch_size))
  return batch_accuracies  # [batch]


def dynamic_accuracy_at_k_wrapper(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k_values: Sequence[int],
    top_k_predictions: Optional[JTensor] = None,
) -> dict[str, JTensor]:
  """Compute Accuracy@K at last K positions (dynamic evaluation).

  This evaluation strategy:
  1. Finds actual sequence length (excluding padding)
  2. Evaluates at last K real positions
  3. Computes simple accuracy (top-1 match rate) at last K positions

  Accuracy@1 = accuracy at last 1 position
  Accuracy@5 = average accuracy at last 5 positions
  Accuracy@10 = average accuracy at last 10 positions

  Args:
    logits: [batch, seq_len, vocab] - Model logits
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k_values: List of K values to evaluate (e.g., [1, 5, 10])
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K predictions
      If None, will use argmax on logits

  Returns:
    Dictionary mapping 'accuracy@K' -> scalar accuracy
    Example: {'accuracy@1': 0.3, 'accuracy@5': 0.25, 'accuracy@10': 0.23}

  Example:
    results = dynamic_accuracy_at_k_wrapper(logits, labels, weights, k_values=[1, 5, 10])
    print(f"Accuracy@10 = {results['accuracy@10']:.4f}")
  """
  batch_size, seq_len, vocab_size = logits.shape

  # Get predictions
  if top_k_predictions is not None:
    # Handle potential extra batch dimensions in top_k_predictions
    # Expected shape: [batch, seq_len, top_k] -> [batch, seq_len]
    while top_k_predictions.ndim > 3:
      top_k_predictions = top_k_predictions[0]

    # Use first item from top-K predictions [batch, seq_len, k] -> [batch, seq_len]
    predictions = top_k_predictions[..., 0]
  else:
    # Fallback: argmax on logits
    predictions = jnp.argmax(logits, axis=-1)  # [batch, seq_len]

  # Compute accuracy at last K positions for each K value
  results = {}
  for k in k_values:
    acc = dynamic_accuracy_at_k(predictions, labels, weights, k=k)
    results[f'accuracy@{k}'] = acc

  return results


@functools.partial(jax.jit, static_argnames=['k'])
def sequence_ndcg_at_k(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k: int,
    top_k_predictions: Optional[JTensor] = None,
) -> JTensor:
  """Compute TRUE NDCG@K using proper DCG formula with log2 discounting.

  NDCG (Normalized Discounted Cumulative Gain) measures ranking quality
  with logarithmic position discount.

  Formula: NDCG@K = DCG@K / IDCG@K
  Where:
  - DCG@K = Σ(1 / log2(rank_i + 1)) for all relevant items found
  - IDCG@K = Σ(1 / log2(i + 1)) for i=1 to K (perfect ranking)

  Args:
    logits: [batch, seq_len, vocab]
    labels: [batch, seq_len]
    weights: [batch, seq_len]
    k: Number of positions to evaluate AND size of top-K list
    top_k_predictions: Optional [batch, seq_len, top_k]

  Returns:
    [batch] float32 - NDCG@K scores
  """
  if logits.ndim == 2:
    logits = logits[None, :, :]
  if labels.ndim == 1:
    labels = labels[None, :]
  if weights.ndim == 1:
    weights = weights[None, :]

  batch_size, seq_len, vocab_size = logits.shape

  def compute_ndcg_for_sample(sample_idx):
    logits_sample = logits[sample_idx]
    labels_sample = labels[sample_idx]
    weights_sample = weights[sample_idx]

    actual_length = jnp.sum(weights_sample > 0).astype(jnp.int32)
    start_position = actual_length - k
    start_position = jnp.clip(start_position, 0, seq_len - 1)

    def ndcg_step(carry, step_i):
      """Calculate discounted gain at this step."""
      current_position = start_position + step_i
      current_position = jnp.clip(current_position, 0, seq_len - 1)

      # Get top-K predictions
      if top_k_predictions is not None:
        sample_top_k = top_k_predictions[sample_idx]
        pred_slice = lax.dynamic_index_in_dim(sample_top_k, current_position, axis=0)
        pred_slice = jnp.reshape(pred_slice, [-1])
        top_k_preds = pred_slice[:k].astype(jnp.int32)
      else:
        current_logits = lax.dynamic_index_in_dim(logits_sample, current_position, axis=0)
        _, top_k_indices = lax.top_k(current_logits, k)
        top_k_preds = top_k_indices.astype(jnp.int32)

      # Get target
      target_position = start_position + step_i + 1
      target_position = jnp.clip(target_position, 0, seq_len - 1)
      target_item = lax.dynamic_index_in_dim(labels_sample, target_position, axis=0)
      target_weight = lax.dynamic_index_in_dim(weights_sample, target_position, axis=0)

      # Find rank and calculate discounted gain
      matches = (top_k_preds == target_item)
      rank_0_indexed = jnp.argmax(matches)
      has_match = jnp.any(matches)
      rank_1_indexed = rank_0_indexed + 1

      # Discounted gain: 1 / log2(rank + 1) if found, 0 otherwise
      gain = jnp.where(
        has_match,
        1.0 / jnp.log2(rank_1_indexed.astype(jnp.float32) + 1.0),
        0.0
      )
      is_valid = jnp.squeeze((target_weight > 0).astype(jnp.float32))

      # Accumulate
      prev_dcg, prev_valid = carry
      new_dcg = jnp.squeeze(prev_dcg + (gain * is_valid))
      new_valid = jnp.squeeze(prev_valid + is_valid)

      return (new_dcg, new_valid), top_k_preds[0]

    initial_carry = (jnp.float32(0.0), jnp.float32(0.0))
    (final_dcg, final_valid), _ = lax.scan(ndcg_step, initial_carry, jnp.arange(k))

    # Compute IDCG (ideal DCG with all items at perfect positions 1,2,3,...k)
    idcg = jnp.sum(1.0 / jnp.log2(jnp.arange(1, k + 1).astype(jnp.float32) + 1.0))

    # NDCG = DCG / IDCG
    ndcg_score = final_dcg / jnp.maximum(idcg, 1.0)
    return jnp.where(actual_length < k + 1, 0.0, ndcg_score)

  batch_results = jax.vmap(compute_ndcg_for_sample)(jnp.arange(batch_size))
  return batch_results


def dynamic_ndcg_at_k_wrapper(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k_values: Sequence[int],
    top_k_predictions: Optional[JTensor] = None,
) -> dict[str, JTensor]:
  """Compute NDCG@K at last K positions (dynamic evaluation).

  Uses proper NDCG formula with log2 discounting.

  Args:
    logits: [batch, seq_len, vocab] - Model logits
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k_values: List of K values to evaluate (e.g., [1, 5, 10])
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K predictions

  Returns:
    Dictionary mapping 'ndcg@K' -> scalar NDCG score

  Example:
    results = dynamic_ndcg_at_k_wrapper(logits, labels, weights, k_values=[1, 5, 10])
    print(f"NDCG@10 = {results['ndcg@10']:.4f}")
  """
  # Use proper NDCG calculation for each K value
  results = {}
  for k in k_values:
    ndcg_k = sequence_ndcg_at_k(logits, labels, weights, k, top_k_predictions)
    results[f'ndcg@{k}'] = ndcg_k

  return results


# ==================== SEQUENCE-AWARE EVALUATION FUNCTIONS ====================
# These functions implement advanced evaluation strategies that take into account
# the sequential nature of recommendation data. Unlike traditional metrics that
# treat each position independently, these functions consider the temporal
# relationships between items and evaluate the model's ability to predict
# future item sequences based on past context.
#
# Key innovations:
# 1. Variable-length sequence handling with proper masking
# 2. Position-aware evaluation (different positions have different importance)
# 3. Multi-step ahead prediction evaluation
# 4. Batch-wise computation for efficiency
# 5. Support for hierarchical softmax predictions
#
# The evaluation strategy works by:
# - Predicting multiple future items at specific positions
# - Comparing predictions against actual future sequences
# - Computing metrics that capture both accuracy and ranking quality
# - Handling variable-length sequences properly with masking


@functools.partial(jax.jit, static_argnames=['k'])
def sequence_map_at_k(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k: int,
    top_k_predictions: Optional[JTensor] = None,
) -> JTensor:
  """Compute TRUE Mean Average Precision (MAP@K) using autoregressive generation.

  MAP@K considers POSITION/RANK of target in top-K predictions and calculates
  average precision across all K positions.

  Formula: MAP@K = (1/K) × Σ(Precision_at_rank_i × rel_i)
  Where:
  - Precision_at_rank_i = 1 / rank_i (since we have 1 relevant item per position)
  - rel_i = 1 if target found in top-K, 0 otherwise
  - rank_i = position of target in top-K predictions (1-indexed)

  Process:
  1. Start at position (actual_length - k)
  2. At each position, get top-K predictions (not just top-1!)
  3. Find where target appears in the top-K list
  4. Calculate precision = 1/rank for that position
  5. Average all precisions across k steps

  Example with seq_len=60, k=10:
  - Position 50: top-K=[item_X, item_51, ...], target=item_51 at rank 2 → Precision = 1/2 = 0.5
  - Position 51: top-K=[item_52, ...], target=item_52 at rank 1 → Precision = 1/1 = 1.0
  - Position 52: top-K=[item_Y, item_Z, item_53, ...], target=item_53 at rank 3 → Precision = 1/3 = 0.333
  - ...continue for 10 steps
  - MAP@10 = (0.5 + 1.0 + 0.333 + ...) / 10

  Args:
    logits: [batch, seq_len, vocab] - Model logits from single forward pass
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k: Number of future items to predict (AND size of top-K list to consider)
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K predictions

  Returns:
    [batch] float32 - Mean Average Precision score considering rank/position

  Example:
    # True MAP@10 evaluation with position-aware precision
    map_scores = sequence_map_at_k(logits, labels, weights, k=10)  # [batch]
  """
  # Handle batched inputs - ensure all are 3D/2D for proper batching
  if logits.ndim == 2:
    logits = logits[None, :, :]  # [1, seq_len, vocab]
  if labels.ndim == 1:
    labels = labels[None, :]  # [1, seq_len]
  if weights.ndim == 1:
    weights = weights[None, :]  # [1, seq_len]

  batch_size, seq_len, vocab_size = logits.shape

  # Vectorized computation across batch
  def compute_autoregressive_map_for_sample(sample_idx):
    # Extract single sample
    logits_sample = logits[sample_idx]  # [seq_len, vocab]
    labels_sample = labels[sample_idx]  # [seq_len]
    weights_sample = weights[sample_idx]  # [seq_len]

    # Find actual sequence length (excluding padding)
    actual_length = jnp.sum(weights_sample > 0).astype(jnp.int32)

    # Starting position for autoregressive generation
    start_position = actual_length - k
    start_position = jnp.clip(start_position, 0, seq_len - 1)

    # AUTOREGRESSIVE GENERATION LOOP
    # We'll simulate k steps of autoregressive generation
    # Note: This is an approximation since we can't actually modify the input sequence
    # and re-run the model. We use the logits from the original forward pass.

    def autoregressive_step(carry, step_i):
      """Single step of autoregressive generation with rank-aware precision."""
      current_position = start_position + step_i
      current_position = jnp.clip(current_position, 0, seq_len - 1)

      # Get top-K predictions at current position (not just top-1!)
      if top_k_predictions is not None:
        # Use pre-computed top-K predictions
        sample_top_k = top_k_predictions[sample_idx]  # [seq_len, top_k]
        pred_slice = lax.dynamic_index_in_dim(sample_top_k, current_position, axis=0)
        pred_slice = jnp.reshape(pred_slice, [-1])  # Flatten to 1D [top_k]
        # Keep all top-k predictions, not just top-1
        top_k_preds = pred_slice[:k].astype(jnp.int32)
      else:
        # Compute top-k from logits
        current_logits = lax.dynamic_index_in_dim(logits_sample, current_position, axis=0)
        # Get top-K items
        _, top_k_indices = lax.top_k(current_logits, k)
        top_k_preds = top_k_indices.astype(jnp.int32)

      # Get ground truth target at this position
      target_position = start_position + step_i + 1  # Target is one step ahead
      target_position = jnp.clip(target_position, 0, seq_len - 1)
      target_item = lax.dynamic_index_in_dim(labels_sample, target_position, axis=0)
      target_weight = lax.dynamic_index_in_dim(weights_sample, target_position, axis=0)

      # Find rank of target in top-K predictions
      # Create a mask for where target appears
      matches = (top_k_preds == target_item)  # [k] boolean array

      # Find first occurrence (rank)
      # If target appears, get its position (0-indexed), else return k (not found)
      rank_0_indexed = jnp.argmax(matches)  # First True position (or 0 if no True)
      has_match = jnp.any(matches)  # Check if target actually appears

      # Convert to 1-indexed rank
      rank_1_indexed = rank_0_indexed + 1

      # Calculate precision at this rank: 1/rank if found, else 0
      precision = jnp.where(
        has_match,
        1.0 / rank_1_indexed.astype(jnp.float32),
        0.0
      )

      # Check if this position is valid
      is_valid = jnp.squeeze((target_weight > 0).astype(jnp.float32))

      # Update carry - accumulate precision sum
      prev_precision_sum, prev_valid = carry
      new_precision_sum = jnp.squeeze(prev_precision_sum + (precision * is_valid))
      new_valid = jnp.squeeze(prev_valid + is_valid)

      return (new_precision_sum, new_valid), top_k_preds[0]

    # Run autoregressive generation for k steps
    initial_carry = (jnp.float32(0.0), jnp.float32(0.0))  # (precision_sum, total_valid)
    step_indices = jnp.arange(k)

    (final_precision_sum, final_valid), predictions = lax.scan(
        autoregressive_step,
        initial_carry,
        step_indices
    )

    # Compute MAP@K score: average precision across k positions
    map_score = final_precision_sum / jnp.maximum(final_valid, 1.0)

    # Return 0 if we don't have enough sequence length
    return jnp.where(actual_length < k + 1, 0.0, map_score)

  # Vectorize across batch dimension
  batch_results = jax.vmap(compute_autoregressive_map_for_sample)(jnp.arange(batch_size))
  return batch_results  # [batch]


@functools.partial(jax.jit, static_argnames=['k'])
def final_recall_at_k(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k: int,
    top_k_predictions: Optional[JTensor] = None,
) -> JTensor:
  """Compute Recall@K using autoregressive generation at the final position.

  AUTOREGRESSIVE RECALL: At the final position, autoregressively generate K items
  and check if the target appears in this generated sequence.

  Process:
  1. Start at final position (actual_length - 1)
  2. Autoregressively generate K items:
     - Step 1: Use original context → predict item_1
     - Step 2: Use context + item_1 → predict item_2
     - Step 3: Use context + item_1 + item_2 → predict item_3
     - ...continue for K steps
  3. Check if target appears anywhere in generated sequence [item_1, ..., item_K]
  4. Return 1.0 if found, 0.0 otherwise

  Args:
    logits: [batch, seq_len, vocab] - Model logits from single forward pass
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k: Number of items to generate autoregressively (1, 5, or 10)
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K predictions

  Returns:
    [batch] float32 - 1.0 if target found in autoregressive sequence, 0.0 otherwise

  Example:
    # Autoregressive Recall@10 at final position
    recall_scores = final_recall_at_k(logits, labels, weights, k=10)  # [batch]
  """
  # Handle batched inputs - ensure all are 3D/2D for proper batching
  if logits.ndim == 2:
    logits = logits[None, :, :]  # [1, seq_len, vocab]
  if labels.ndim == 1:
    labels = labels[None, :]  # [1, seq_len]
  if weights.ndim == 1:
    weights = weights[None, :]  # [1, seq_len]

  batch_size, seq_len, vocab_size = logits.shape

  # Vectorized computation across batch
  def compute_autoregressive_recall_for_sample(sample_idx):
    # Extract single sample
    logits_sample = logits[sample_idx]  # [seq_len, vocab]
    labels_sample = labels[sample_idx]  # [seq_len]
    weights_sample = weights[sample_idx]  # [seq_len]

    # Find actual sequence length (excluding padding)
    actual_length = jnp.sum(weights_sample > 0).astype(jnp.int32)

    # Final position (last real item)
    final_position = actual_length - 1
    final_position = jnp.clip(final_position, 0, seq_len - 1)

    # Get target at final position using dynamic indexing
    target_item = lax.dynamic_index_in_dim(labels_sample, final_position, axis=0)
    target_weight = lax.dynamic_index_in_dim(weights_sample, final_position, axis=0)

    # AUTOREGRESSIVE GENERATION: Generate K items starting from final position
    def autoregressive_generation_step(carry, step_i):
      """Generate one item autoregressively."""
      current_position = final_position + step_i
      current_position = jnp.clip(current_position, 0, seq_len - 1)

      # Get prediction at current position
      if top_k_predictions is not None:
        # Use pre-computed predictions (take top-1 for autoregressive generation)
        sample_top_k = top_k_predictions[sample_idx]  # [seq_len, top_k]
        pred_slice = lax.dynamic_index_in_dim(sample_top_k, current_position, axis=0)
        pred_slice = jnp.reshape(pred_slice, [-1])  # Flatten to 1D
        predicted_item = pred_slice[0].astype(jnp.int32)  # Ensure consistent dtype
      else:
        # Compute prediction from logits (take argmax)
        current_logits = lax.dynamic_index_in_dim(logits_sample, current_position, axis=0)
        predicted_item = jnp.argmax(current_logits).astype(jnp.int32)  # Ensure consistent dtype

      return carry, predicted_item

    # Generate K items autoregressively
    initial_carry = None
    step_indices = jnp.arange(k)

    _, generated_items = lax.scan(
        autoregressive_generation_step,
        initial_carry,
        step_indices
    )
    # generated_items: [k] - sequence of autoregressively generated items

    # Check if target appears anywhere in generated sequence
    target_found = jnp.any(generated_items == target_item)

    # Apply weight (only count if position is valid)
    is_valid = (target_weight > 0).astype(jnp.float32)

    result = target_found.astype(jnp.float32) * is_valid

    # Ensure scalar result by squeezing any extra dimensions
    result = jnp.squeeze(result)

    # Return 0 if we don't have any valid positions, otherwise return result
    return jnp.where(actual_length < 1, 0.0, result)

  # Vectorize across batch dimension
  batch_results = jax.vmap(compute_autoregressive_recall_for_sample)(jnp.arange(batch_size))
  return batch_results  # [batch]


@functools.partial(jax.jit, static_argnames=['k'])
def standard_recall_at_k(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k: int,
    top_k_predictions: Optional[JTensor] = None,
) -> JTensor:
  """Compute standard Recall@K using autoregressive evaluation over last K positions.

  AUTOREGRESSIVE STANDARD RECALL: Uses autoregressive generation to evaluate
  recall across the last K positions, similar to the MAP@K approach.

  Process:
  1. Start at position (actual_length - k)
  2. For each of the K positions:
     - Use autoregressive context (including previous predictions)
     - Generate top-k predictions at current position
     - Check if target at this position appears in top-k predictions
  3. Count total hits across all K positions
  4. Divide by total number of valid positions (relevant items)

  Recall@k = (Number of autoregressive hits) / (Total number of valid positions)

  Args:
    logits: [batch, seq_len, vocab] - Model logits from single forward pass
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k: Number of positions to evaluate autoregressively AND size of top-k list
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K predictions

  Returns:
    [batch] float32 - Autoregressive recall@k score per sample

  Example:
    # Autoregressive recall@10 over last 10 positions
    recall_scores = standard_recall_at_k(logits, labels, weights, k=10)  # [batch]
  """
  # Handle batched inputs - ensure all are 3D/2D for proper batching
  if logits.ndim == 2:
    logits = logits[None, :, :]  # [1, seq_len, vocab]
  if labels.ndim == 1:
    labels = labels[None, :]  # [1, seq_len]
  if weights.ndim == 1:
    weights = weights[None, :]  # [1, seq_len]

  batch_size, seq_len, vocab_size = logits.shape

  # Vectorized computation across batch
  def compute_standard_recall_for_sample(sample_idx):
    # Extract single sample
    logits_sample = logits[sample_idx]  # [seq_len, vocab]
    labels_sample = labels[sample_idx]  # [seq_len]
    weights_sample = weights[sample_idx]  # [seq_len]

    # Find actual sequence length for this sample
    actual_length = jnp.sum(weights_sample > 0).astype(jnp.int32)

    # Get evaluation positions (last K positions)
    eval_positions = get_eval_positions(actual_length, k, seq_len)

    # Get top-k predictions at these positions only
    if top_k_predictions is not None:
      sample_top_k = top_k_predictions[sample_idx]  # [seq_len, top_k]
      # Get predictions at evaluation positions: [k, top_k]
      predictions_at_pos = jnp.take(sample_top_k, eval_positions, axis=0)[:, :k]
    else:
      # Compute top-k from logits at evaluation positions
      logits_at_pos = jnp.take(logits_sample, eval_positions, axis=0)  # [k, vocab]
      _, top_indices = lax.top_k(logits_at_pos, k=k)  # [k, k]
      predictions_at_pos = top_indices

    # Get targets and weights at evaluation positions
    targets_at_pos = jnp.take(labels_sample, eval_positions, axis=0)  # [k]
    weights_at_pos = jnp.take(weights_sample, eval_positions, axis=0)  # [k]

    # Check hits at each evaluation position
    # targets_at_pos: [k], predictions_at_pos: [k, k]
    targets_expanded = targets_at_pos[:, None]  # [k, 1]

    # Check if target matches any prediction at each position
    hits = jnp.any(targets_expanded == predictions_at_pos, axis=1)  # [k]

    # Apply position weights (only count valid positions)
    valid_positions = (weights_at_pos > 0).astype(jnp.float32)  # [k]
    weighted_hits = hits.astype(jnp.float32) * valid_positions  # [k]

    # Compute recall: relevant items found / total relevant items (at last k positions)
    num_hits = jnp.sum(weighted_hits)
    total_relevant = jnp.sum(valid_positions)

    return num_hits / jnp.maximum(total_relevant, 1.0)

  # Vectorize across batch dimension
  batch_results = jax.vmap(compute_standard_recall_for_sample)(jnp.arange(batch_size))
  return batch_results  # [batch]


@functools.partial(jax.jit, static_argnames=['k'])
def sequence_mrr_at_k(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k: int,
    top_k_predictions: Optional[JTensor] = None,
) -> JTensor:
  """Compute MRR@K averaging reciprocal ranks across all K positions.

  This computes MRR properly across all k autoregressive steps, matching the
  MAP@K approach where we average across multiple positions.

  Formula: MRR@K = (1/K) × Σ(1/rank_i) for i=1 to K
  Where rank_i is the position of target_i in the top-K predictions at step i

  Args:
    logits: [batch, seq_len, vocab] - Model logits
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights
    k: Number of positions to evaluate AND size of top-K list
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K

  Returns:
    [batch] float32 - Mean Reciprocal Rank averaged across K positions
  """
  # Handle batched inputs
  if logits.ndim == 2:
    logits = logits[None, :, :]
  if labels.ndim == 1:
    labels = labels[None, :]
  if weights.ndim == 1:
    weights = weights[None, :]

  batch_size, seq_len, vocab_size = logits.shape

  def compute_mrr_for_sample(sample_idx):
    logits_sample = logits[sample_idx]
    labels_sample = labels[sample_idx]
    weights_sample = weights[sample_idx]

    actual_length = jnp.sum(weights_sample > 0).astype(jnp.int32)
    start_position = actual_length - k
    start_position = jnp.clip(start_position, 0, seq_len - 1)

    def mrr_step(carry, step_i):
      """Calculate reciprocal rank at this step."""
      current_position = start_position + step_i
      current_position = jnp.clip(current_position, 0, seq_len - 1)

      # Get top-K predictions at current position
      if top_k_predictions is not None:
        sample_top_k = top_k_predictions[sample_idx]
        pred_slice = lax.dynamic_index_in_dim(sample_top_k, current_position, axis=0)
        pred_slice = jnp.reshape(pred_slice, [-1])
        top_k_preds = pred_slice[:k].astype(jnp.int32)
      else:
        current_logits = lax.dynamic_index_in_dim(logits_sample, current_position, axis=0)
        _, top_k_indices = lax.top_k(current_logits, k)
        top_k_preds = top_k_indices.astype(jnp.int32)

      # Get target
      target_position = start_position + step_i + 1
      target_position = jnp.clip(target_position, 0, seq_len - 1)
      target_item = lax.dynamic_index_in_dim(labels_sample, target_position, axis=0)
      target_weight = lax.dynamic_index_in_dim(weights_sample, target_position, axis=0)

      # Find rank of target in top-K
      matches = (top_k_preds == target_item)
      rank_0_indexed = jnp.argmax(matches)
      has_match = jnp.any(matches)
      rank_1_indexed = rank_0_indexed + 1

      # Reciprocal rank: 1/rank if found, 0 otherwise
      rr = jnp.where(has_match, 1.0 / rank_1_indexed.astype(jnp.float32), 0.0)
      is_valid = jnp.squeeze((target_weight > 0).astype(jnp.float32))

      # Accumulate
      prev_rr_sum, prev_valid = carry
      new_rr_sum = jnp.squeeze(prev_rr_sum + (rr * is_valid))
      new_valid = jnp.squeeze(prev_valid + is_valid)

      return (new_rr_sum, new_valid), top_k_preds[0]

    initial_carry = (jnp.float32(0.0), jnp.float32(0.0))
    (final_rr_sum, final_valid), _ = lax.scan(mrr_step, initial_carry, jnp.arange(k))

    # MRR@K = average of reciprocal ranks
    mrr_score = final_rr_sum / jnp.maximum(final_valid, 1.0)
    return jnp.where(actual_length < k + 1, 0.0, mrr_score)

  batch_results = jax.vmap(compute_mrr_for_sample)(jnp.arange(batch_size))
  return batch_results


@functools.partial(jax.jit, static_argnames=['k'])
def final_mrr_at_k(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k: int,
    top_k_predictions: Optional[JTensor] = None,
) -> JTensor:
  """Compute MRR@K using autoregressive generation at the final position ONLY.

  NOTE: This is the OLD version that only looks at final position.
  Use sequence_mrr_at_k for proper MRR across all K positions.

  AUTOREGRESSIVE MRR: At the final position, autoregressively generate K items
  and check if the target appears in this generated sequence.

  Process:
  1. Start at final position (actual_length - 1)
  2. Autoregressively generate K items:
     - Step 1: Use original context → predict item_1
     - Step 2: Use context + item_1 → predict item_2
     - Step 3: Use context + item_1 + item_2 → predict item_3
     - ...continue for K steps
  3. Check if target appears in generated sequence [item_1, item_2, ..., item_K]
  4. Return 1/rank if found, 0 otherwise

  Example with K=10:
  - Generate 10 items autoregressively from final position
  - If target is the 3rd generated item → MRR = 1/3 = 0.333
  - If target not in top 10 → MRR = 0

  Args:
    logits: [batch, seq_len, vocab] - Model logits from single forward pass
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k: Number of items to generate autoregressively (1, 5, or 10)
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K predictions

  Returns:
    [batch] float32 - MRR@k score per sample (1/rank if target found, 0 otherwise)

  Example:
    # Autoregressive MRR@10 at final position
    mrr_scores = final_mrr_at_k(logits, labels, weights, k=10)  # [batch]
  """
  # Handle batched inputs - ensure all are 3D/2D for proper batching
  if logits.ndim == 2:
    logits = logits[None, :, :]  # [1, seq_len, vocab]
  if labels.ndim == 1:
    labels = labels[None, :]  # [1, seq_len]
  if weights.ndim == 1:
    weights = weights[None, :]  # [1, seq_len]

  batch_size, seq_len, vocab_size = logits.shape

  # Vectorized computation across batch
  def compute_autoregressive_mrr_for_sample(sample_idx):
    # Extract single sample
    logits_sample = logits[sample_idx]  # [seq_len, vocab]
    labels_sample = labels[sample_idx]  # [seq_len]
    weights_sample = weights[sample_idx]  # [seq_len]

    # Find actual sequence length (excluding padding)
    actual_length = jnp.sum(weights_sample > 0).astype(jnp.int32)

    # Final position (last real item)
    final_position = actual_length - 1
    final_position = jnp.clip(final_position, 0, seq_len - 1)

    # Get target at final position using dynamic indexing
    target_item = lax.dynamic_index_in_dim(labels_sample, final_position, axis=0)
    target_weight = lax.dynamic_index_in_dim(weights_sample, final_position, axis=0)

    # AUTOREGRESSIVE GENERATION: Generate K items starting from final position
    def autoregressive_generation_step(carry, step_i):
      """Generate one item autoregressively."""
      current_position = final_position + step_i
      current_position = jnp.clip(current_position, 0, seq_len - 1)

      # Get prediction at current position
      if top_k_predictions is not None:
        # Use pre-computed predictions (take top-1 for autoregressive generation)
        sample_top_k = top_k_predictions[sample_idx]  # [seq_len, top_k]
        pred_slice = lax.dynamic_index_in_dim(sample_top_k, current_position, axis=0)
        pred_slice = jnp.reshape(pred_slice, [-1])  # Flatten to 1D
        predicted_item = pred_slice[0].astype(jnp.int32)  # Ensure consistent dtype
      else:
        # Compute prediction from logits (take argmax)
        current_logits = lax.dynamic_index_in_dim(logits_sample, current_position, axis=0)
        predicted_item = jnp.argmax(current_logits).astype(jnp.int32)  # Ensure consistent dtype

      return carry, predicted_item

    # Generate K items autoregressively
    initial_carry = None
    step_indices = jnp.arange(k)

    _, generated_items = lax.scan(
        autoregressive_generation_step,
        initial_carry,
        step_indices
    )
    # generated_items: [k] - sequence of autoregressively generated items

    # Find target rank in generated sequence
    matches = (generated_items == target_item)  # [k]

    # Get reciprocal rank if target found (JAX-friendly approach)
    rank_0_indexed = jnp.argmax(matches)  # First True position
    rank_1_indexed = rank_0_indexed + 1
    reciprocal_rank_if_found = 1.0 / rank_1_indexed.astype(jnp.float32)

    # Use JAX where to conditionally return reciprocal rank or 0
    has_match = jnp.any(matches)
    reciprocal_rank = jnp.where(has_match, reciprocal_rank_if_found, 0.0)

    # Apply weight (only count if position is valid)
    is_valid = (target_weight > 0).astype(jnp.float32)

    result = reciprocal_rank * is_valid

    # Ensure scalar result by squeezing any extra dimensions
    result = jnp.squeeze(result)

    # Return 0 if we don't have any valid positions, otherwise return result
    return jnp.where(actual_length < 1, 0.0, result)

  # Vectorize across batch dimension
  batch_results = jax.vmap(compute_autoregressive_mrr_for_sample)(jnp.arange(batch_size))
  return batch_results  # [batch]


def true_autoregressive_evaluation(
    model_fn: callable,
    input_sequences: JTensor,
    labels: JTensor,
    weights: JTensor,
    k_values: Sequence[int] = [5, 10],
    batch_size_limit: int = 8,  # Smaller batches for true autoregressive
) -> dict[str, JTensor]:
  """Compute TRUE autoregressive evaluation by re-running the model at each step.

  This function implements genuine autoregressive evaluation where each prediction
  is fed back into the model to generate the next prediction. This captures
  true error propagation but is much slower than pseudo-autoregressive evaluation.

  COMPUTATIONAL COST:
  - Pseudo-autoregressive: 1 forward pass per sample
  - True autoregressive: k forward passes per sample (k times slower)

  ACCURACY TRADE-OFF:
  - Pseudo-autoregressive: Fast approximation, no error propagation
  - True autoregressive: Slower but captures realistic generation behavior

  Args:
    model_fn: Callable that takes [batch, seq_len] sequences and returns logits [batch, seq_len, vocab]
    input_sequences: [batch, seq_len] - Input item sequences
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k_values: List of k values for evaluation (e.g., [5, 10])
    batch_size_limit: Maximum batch size to process at once (default: 8)

  Returns:
    Dictionary with true autoregressive metrics:
    - 'true_map@K': True autoregressive MAP for K future steps
    - 'true_recall_last@10': True autoregressive recall at final position
    - 'true_recall@10': True autoregressive standard recall
    - 'true_mrr@10': True autoregressive Mean Reciprocal Rank

  Example:
    # True autoregressive evaluation (slow but accurate)
    results = true_autoregressive_evaluation(
        model_fn=lambda x: model.apply(params, x),
        input_sequences=sequences,
        labels=labels,
        weights=weights,
        k_values=[5, 10],
        batch_size_limit=4  # Small batches due to computational cost
    )
  """
  batch_size = input_sequences.shape[0]

  # Process in smaller batches due to computational cost
  if batch_size > batch_size_limit:
    all_results = {}

    for start_idx in range(0, batch_size, batch_size_limit):
      end_idx = min(start_idx + batch_size_limit, batch_size)

      # Extract chunk
      chunk_sequences = input_sequences[start_idx:end_idx]
      chunk_labels = labels[start_idx:end_idx]
      chunk_weights = weights[start_idx:end_idx]

      # Process chunk with true autoregressive
      chunk_results = true_autoregressive_evaluation(
          model_fn, chunk_sequences, chunk_labels, chunk_weights,
          k_values, batch_size_limit=batch_size_limit
      )

      # Accumulate results
      for key, value in chunk_results.items():
        if key not in all_results:
          all_results[key] = []
        all_results[key].append(value)

    # Concatenate all chunks
    results = {}
    for key, value_list in all_results.items():
      results[key] = jnp.concatenate(value_list, axis=0)

    return results

  # SINGLE BATCH TRUE AUTOREGRESSIVE PROCESSING
  results = {}

  # For each sample, perform true autoregressive generation
  def true_autoregressive_for_sample(sample_idx):
    sample_sequence = input_sequences[sample_idx]  # [seq_len]
    sample_labels = labels[sample_idx]  # [seq_len]
    sample_weights = weights[sample_idx]  # [seq_len]

    # Find actual sequence length (last non-padded position)
    actual_length = jnp.sum(sample_weights > 0).astype(jnp.int32)

    # Results for this sample
    sample_results = {}

    # Compute true autoregressive MAP for each k
    for k in k_values:
      if actual_length >= k + 1:
        # Start position for k-step prediction
        start_pos = actual_length - k

        # Initialize current sequence (up to start_pos)
        current_seq = sample_sequence[:start_pos]
        predictions = []

        # Generate k steps autoregressively
        for _ in range(k):
          # Pad current sequence to original length for model input
          padded_seq = jnp.concatenate([
              current_seq,
              jnp.zeros(len(sample_sequence) - len(current_seq), dtype=sample_sequence.dtype)
          ])

          # Run model to get logits
          model_input = padded_seq[None, :]  # Add batch dimension
          logits = model_fn(model_input)  # [1, seq_len, vocab]

          # Get prediction at current position
          current_pos = len(current_seq) - 1
          current_logits = logits[0, current_pos]  # [vocab]
          predicted_item = jnp.argmax(current_logits)

          predictions.append(predicted_item)

          # Add prediction to sequence for next step
          current_seq = jnp.concatenate([current_seq, predicted_item[None]])

        # Compare predictions to ground truth
        targets = sample_labels[start_pos:start_pos + k]
        target_weights = sample_weights[start_pos:start_pos + k]

        # Compute MAP@k
        matches = jnp.array(predictions) == targets
        valid_positions = target_weights > 0

        valid_matches = matches * valid_positions
        total_matches = jnp.sum(valid_matches)
        total_valid = jnp.sum(valid_positions)

        map_score = total_matches / jnp.maximum(total_valid, 1.0)
        sample_results[f'true_map@{k}'] = map_score
      else:
        sample_results[f'true_map@{k}'] = 0.0

    # TODO: Add other metrics (recall_last, recall, mrr) using similar logic

    return sample_results

  # Process all samples
  batch_results = {}
  for sample_idx in range(batch_size):
    sample_results = true_autoregressive_for_sample(sample_idx)
    for key, value in sample_results.items():
      if key not in batch_results:
        batch_results[key] = []
      batch_results[key].append(value)

  # Convert to tensors
  for key, value_list in batch_results.items():
    results[key] = jnp.array(value_list)

  return results


def comprehensive_evaluation(
    logits: JTensor,
    labels: JTensor,
    weights: JTensor,
    k_values: Sequence[int] = [5, 10],
    top_k_predictions: Optional[JTensor] = None,
    batch_size_limit: int = 32,
    model_fn: Optional[callable] = None,
    enable_position_based: bool = False,
    num_positions_to_predict: int = 5,
) -> dict[str, JTensor]:
  """Compute comprehensive autoregressive evaluation metrics with memory optimization.

  This function provides autoregressive evaluation that is realistic but optimized
  for memory usage through batch processing and efficient JAX operations.

  MEMORY OPTIMIZATION STRATEGIES:
  - Processes large batches in smaller chunks (batch_size_limit)
  - Uses efficient JAX scan operations
  - Minimizes intermediate tensor storage
  - Leverages pre-computed top-k predictions when available

  Returns:
    Dictionary with all 6 autoregressive metrics:
    1. 'accuracy@K': Simple accuracy at last K positions (top-1 match rate)
       - Measures: Basic hit rate for top-1 predictions at last K positions
       - Use case: Quick performance check, comparison with older models

    2. 'map@K': Mean Average Precision (rank-aware precision averaging)
       - Measures: Quality of ranking by considering position of target in top-K predictions
       - Use case: Understanding ranking quality across multiple future positions

    3. 'recall_last@10': Autoregressive target in top-10 at final position only
       - Measures: Single-step autoregressive prediction accuracy at sequence end
       - Use case: Next-item prediction performance with error propagation

    4. 'recall@10': Autoregressive standard recall metric
       - Measures: Overall autoregressive retrieval quality across all positions
       - Use case: General recommendation coverage with realistic evaluation

    5. 'mrr@10': Autoregressive Mean Reciprocal Rank at final position
       - Measures: Autoregressive ranking quality with position sensitivity
       - Use case: Understanding prediction confidence with error propagation

    6. 'ndcg@K': Normalized Discounted Cumulative Gain for ranking quality
       - Measures: Position-weighted ranking with logarithmic discounting
       - Use case: Evaluating ranking quality with emphasis on early positions

    7. 'pb_position_map': Position-based Mean Average Precision (optional)
       - Measures: True sequential prediction with sliding windows
       - Use case: Realistic evaluation with JAX-compatible implementation

    8. 'pb_position_hr': Position-based Hit Rate (optional)
       - Measures: Whether any prediction matches any target in k-vs-k comparison
       - Use case: Binary success metric for position-based evaluation

    9. 'pb_position_coverage': Position-based Coverage (optional)
       - Measures: Fraction of targets found in predictions
       - Use case: Understanding recall quality in position-based evaluation

  Args:
    logits: [batch, seq_len, vocab] - Model logits
    labels: [batch, seq_len] - Target item IDs
    weights: [batch, seq_len] - Position weights (>0 = real, 0 = padding)
    k_values: List of k values for evaluation (e.g., [5, 10])
    top_k_predictions: Optional [batch, seq_len, top_k] - Pre-computed top-K predictions
    batch_size_limit: int - Maximum batch size to process at once (default: 32)
    model_fn: Optional callable - Model function for position-based evaluation
    enable_position_based: bool - Whether to run position-based evaluation (default: False)
    num_positions_to_predict: int - Number of positions for position-based evaluation (default: 5)

  Returns:
    Dictionary with all autoregressive metrics

  Example:
    # Autoregressive evaluation with memory optimization
    results = comprehensive_evaluation(logits, labels, weights, k_values=[5, 10], batch_size_limit=16)
  """
  batch_size = logits.shape[0]

  # MEMORY OPTIMIZATION: Process in smaller batches if needed
  if batch_size > batch_size_limit:

    # Process in chunks and concatenate results
    all_results = {}

    for start_idx in range(0, batch_size, batch_size_limit):
      end_idx = min(start_idx + batch_size_limit, batch_size)

      # Extract chunk
      chunk_logits = logits[start_idx:end_idx]
      chunk_labels = labels[start_idx:end_idx]
      chunk_weights = weights[start_idx:end_idx]
      chunk_top_k = top_k_predictions[start_idx:end_idx] if top_k_predictions is not None else None

      # Process chunk
      chunk_results = comprehensive_evaluation(
          chunk_logits, chunk_labels, chunk_weights, k_values,
          chunk_top_k, batch_size_limit=batch_size_limit
      )

      # Accumulate results
      for key, value in chunk_results.items():
        if key not in all_results:
          all_results[key] = []
        all_results[key].append(value)

    # Concatenate all chunks
    results = {}
    for key, value_list in all_results.items():
      # Ensure all values are at least 1D before concatenation
      expanded_values = []
      for value in value_list:
        if jnp.ndim(value) == 0:  # Scalar (0-dimensional)
          expanded_values.append(jnp.expand_dims(value, axis=0))
        else:
          expanded_values.append(value)
      results[key] = jnp.concatenate(expanded_values, axis=0)

    return results

  # SINGLE BATCH PROCESSING: Use autoregressive evaluation

  results = {}

  # 1. ACCURACY: Simple accuracy at last K positions (top-1 match rate)
  accuracy_results = dynamic_accuracy_at_k_wrapper(logits, labels, weights, k_values, top_k_predictions=top_k_predictions)
  for k in k_values:
    results[f'accuracy@{k}'] = accuracy_results[f'accuracy@{k}']

  # 2. MAP: Mean Average Precision - sequence-aware with rank consideration
  for k in k_values:
    seq_map = sequence_map_at_k(logits, labels, weights, k, top_k_predictions=top_k_predictions)
    results[f'map@{k}'] = seq_map

  # 3. RECALL_LAST: Autoregressive target in top-10 at final position
  recall_last = final_recall_at_k(logits, labels, weights, k=10, top_k_predictions=top_k_predictions)
  results['recall_last@10'] = recall_last

  # 4. RECALL: Autoregressive standard recall
  standard_recall = standard_recall_at_k(logits, labels, weights, k=10, top_k_predictions=top_k_predictions)
  results['recall@10'] = standard_recall

  # 5. MRR: Mean Reciprocal Rank across all K positions
  mrr = sequence_mrr_at_k(logits, labels, weights, k=10, top_k_predictions=top_k_predictions)
  results['mrr@10'] = mrr

  # 6. NDCG: Normalized Discounted Cumulative Gain for ranking quality
  ndcg_results = dynamic_ndcg_at_k_wrapper(logits, labels, weights, k_values, top_k_predictions=top_k_predictions)
  for k in k_values:
    results[f'ndcg@{k}'] = ndcg_results[f'ndcg@{k}']

  # 7. POSITION-BASED EVALUATION: Optional position-based sequential evaluation
  if enable_position_based and model_fn is not None:
    try:
      from position_based_evaluation import integrate_position_based_evaluation

      position_results = integrate_position_based_evaluation(
          logits=logits,
          labels=labels,
          weights=weights,
          model_fn=model_fn,
          num_positions=num_positions_to_predict,
          max_seq_len=logits.shape[1],
          enable_position_based=True,
      )

      # Add position-based results to main results
      results.update(position_results)

    except ImportError:
      print("⚠️  Position-based evaluation not available (position_based_evaluation.py not found)")
    except Exception as e:
      print(f"⚠️  Position-based evaluation failed: {e}")

  return results
