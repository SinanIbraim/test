"""
Rejection Sampling Wrapper for ReplayBuffer

Balances batch sampling using visit counts heatmap.
"""

import numpy as np
import torch
from stable_baselines3.common.buffers import ReplayBuffer


class RejectionSamplingReplayBuffer:
    """
    Wrapper around ReplayBuffer that uses rejection sampling based on visit counts.

    Automatically balances batches by rejecting samples from over-visited regions.
    Uses min-max normalization: p_reject = (visits - min) / (max - min)
    """

    def __init__(
        self,
        replay_buffer: ReplayBuffer,
        visit_grid: np.ndarray,
        max_x: float = 2.5,
        top_y: float = 4.0,
        max_rejection_attempts: int = 10,
        rejection_power: float = 1.0,
    ):
        """
        Args:
            replay_buffer: The underlying ReplayBuffer to sample from
            visit_grid: 2D array of visit counts [grid_size_x, grid_size_y]
            max_x: Maximum x coordinate (for grid mapping)
            top_y: Maximum y coordinate (for grid mapping)
            max_rejection_attempts: Maximum number of rejection attempts per sample
            rejection_power: Power to raise p_reject (>1 = more aggressive, <1 = softer)
        """
        self.rb = replay_buffer
        self.visit_grid = visit_grid
        self.max_x = max_x
        self.top_y = top_y
        self.max_rejection_attempts = max_rejection_attempts
        self.rejection_power = rejection_power

        self.grid_size_x, self.grid_size_y = visit_grid.shape

        # Pre-compute rejection probabilities
        self._update_rejection_probs()

        # Statistics tracking
        self.total_attempts = 0
        self.total_rejections = 0

    def _update_rejection_probs(self):
        """Update rejection probability map based on current visit counts."""
        # Use logarithmic scale for better distribution
        log_visits = np.log1p(self.visit_grid)  # log(1 + x) to handle zero visits
        min_log = log_visits.min()
        max_log = log_visits.max()

        if max_log > min_log:
            # Min-max normalization on log scale: [0, 1]
            normalized = (log_visits - min_log) / (max_log - min_log)
            # Apply power transformation for aggressiveness control
            self.p_reject_grid = normalized ** self.rejection_power
        else:
            # All cells visited equally, no rejection
            self.p_reject_grid = np.zeros_like(self.visit_grid, dtype=np.float32)

    def _get_rejection_prob(self, obs: np.ndarray) -> float:
        """
        Get rejection probability for a given observation based on its position.

        Args:
            obs: Observation array (at least 2D with x, y as first two elements)

        Returns:
            Rejection probability in [0, 1]
        """
        # Handle both shapes: (obs_dim,) and (1, obs_dim)
        if len(obs.shape) > 1:
            obs = obs[0]

        x = float(obs[0])
        y = float(obs[1])

        # Map to grid indices
        grid_x = int((x + self.max_x) / (2 * self.max_x) * self.grid_size_x)
        grid_y = int(y / self.top_y * self.grid_size_y)

        # Clip to valid range
        grid_x = np.clip(grid_x, 0, self.grid_size_x - 1)
        grid_y = np.clip(grid_y, 0, self.grid_size_y - 1)

        return float(self.p_reject_grid[grid_x, grid_y])

    def sample(self, batch_size: int, env=None):
        """
        Sample a batch with rejection sampling based on visit counts.

        Args:
            batch_size: Number of samples to return
            env: Environment (passed through to underlying buffer)

        Returns:
            ReplayBufferSamples with balanced spatial distribution
        """
        accepted_indices = []
        attempts = 0
        max_total_attempts = batch_size * self.max_rejection_attempts

        while len(accepted_indices) < batch_size and attempts < max_total_attempts:
            # Sample a candidate index
            if self.rb.full:
                candidate_idx = np.random.randint(0, self.rb.buffer_size)
            else:
                candidate_idx = np.random.randint(0, self.rb.pos)

            # Get observation
            obs = self.rb.observations[candidate_idx]

            # Compute rejection probability
            p_reject = self._get_rejection_prob(obs)

            # Accept or reject
            self.total_attempts += 1
            if np.random.random() > p_reject:
                accepted_indices.append(candidate_idx)
            else:
                self.total_rejections += 1

            attempts += 1

        # If we didn't get enough samples (unlikely), fill with uniform sampling
        if len(accepted_indices) < batch_size:
            remaining = batch_size - len(accepted_indices)
            if self.rb.full:
                extra_indices = np.random.randint(0, self.rb.buffer_size, size=remaining)
            else:
                extra_indices = np.random.randint(0, self.rb.pos, size=remaining)
            accepted_indices.extend(extra_indices.tolist())

        # Convert to batch using accepted indices
        batch_indices = np.array(accepted_indices[:batch_size])

        # Manually construct batch (similar to ReplayBuffer.sample)
        data = self.rb._get_samples(batch_indices, env=env)

        return data

    def update_visit_grid(self, visit_grid: np.ndarray):
        """Update the visit grid and recompute rejection probabilities."""
        self.visit_grid = visit_grid
        self._update_rejection_probs()

    def get_stats(self) -> dict:
        """Get statistics about rejection sampling."""
        rejection_rate = (
            self.total_rejections / self.total_attempts if self.total_attempts > 0 else 0.0
        )
        return {
            "min_visits": float(self.visit_grid.min()),
            "max_visits": float(self.visit_grid.max()),
            "mean_visits": float(self.visit_grid.mean()),
            "min_p_reject": float(self.p_reject_grid.min()),
            "max_p_reject": float(self.p_reject_grid.max()),
            "mean_p_reject": float(self.p_reject_grid.mean()),
            "rejection_rate": float(rejection_rate),
            "total_attempts": int(self.total_attempts),
            "total_rejections": int(self.total_rejections),
        }

    def reset_stats(self):
        """Reset rejection statistics."""
        self.total_attempts = 0
        self.total_rejections = 0

    # Forward other attributes to underlying buffer
    def __getattr__(self, name):
        return getattr(self.rb, name)
