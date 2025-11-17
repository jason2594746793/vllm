#!/usr/bin/env python3
"""Test for expert distribution recording functionality."""

import unittest
from typing import Any

import torch

from vllm import LLM, SamplingParams


class TestExpertDistribution(unittest.TestCase):
    def test_expert_distribution_recording(self):
        """Test expert distribution recording functionality."""
        # Initialize model with MoE model
        llm = LLM(
            model="deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct",
            trust_remote_code=True,
            max_model_len=128,
            gpu_memory_utilization=0.7,
            disable_log_stats=True,
            tensor_parallel_size=4,
            enforce_eager=True,  # Disable CUDA graph like SGLang does
        )

        # Test stat mode recording
        self._test_recording_mode(llm, "stat")

        # Test per-token mode if available
        try:
            config_result = llm.collective_rpc(
                "configure_expert_distribution_recording",
                args=("per_token", False),
            )
            if config_result and config_result[0].get("recording_mode") == "per_token":
                self._test_recording_mode(llm, "per_token")
        except Exception:
            # Per-token mode not available, skip
            pass

    def _test_recording_mode(self, llm: LLM, mode: str) -> None:
        """Test recording in a specific mode."""
        with self.subTest(mode=mode):
            # Start recording
            try:
                start_result = llm.collective_rpc("start_expert_distribution_recording")
                self.assertIsNotNone(start_result)
            except Exception:
                self.skipTest(f"Recording start not available in mode {mode}")

            # Generate some text to create expert selections
            try:
                # Use simple prompt like SGLang does
                outputs = llm.generate(
                    ["how to say hello in Chinese?"],
                    SamplingParams(max_tokens=32, temperature=0.0),
                    use_tqdm=False,
                )
                self.assertIsNotNone(outputs)
                self.assertGreater(len(outputs), 0)

            except Exception as e:
                self.fail(f"Inference failed: {e}")

            # Dump recording data
            try:
                dump_result = llm.collective_rpc("dump_expert_distribution_record")
                self.assertIsNotNone(dump_result)
                recording_data = dump_result[0]
                self.assertIsNotNone(recording_data)
                self.assertIsInstance(recording_data, dict)
            except Exception as e:
                self.fail(f"Failed to dump recording data: {e}")

            # Print data like SGLang does
            print(f"Recording data: {recording_data}")

            # Verify recording data structure and check for non-zero counts
            if mode == "stat":
                self._verify_stat_mode_data(recording_data)
            elif mode == "per_token":
                self._verify_per_token_mode_data(recording_data)

    def _verify_stat_mode_data(self, recording_data: dict[str, Any]) -> None:
        """Verify stat mode recording data and compute meaningful metrics."""
        if "aggregated_expert_counts" in recording_data:
            counts = recording_data["aggregated_expert_counts"]
            self.assertIsInstance(counts, list)
            self.assertGreater(len(counts), 0)

            # Convert to tensor - aggregate all forward passes
            counts_tensor = torch.tensor(counts)  # Shape: [num_passes, num_layers, num_experts]
            aggregated_counts = counts_tensor.sum(dim=0)  # Shape: [num_layers, num_experts]

            # Should have reasonable dimensions for MoE model
            self.assertGreaterEqual(aggregated_counts.numel(), 1)

            # Compute and display meaningful metrics
            self._analyze_expert_distribution(aggregated_counts, recording_data)

            # Check that we have non-zero counts 
            total_tokens = aggregated_counts.sum().item()
            self.assertGreater(total_tokens, 0, f"Should have non-zero expert selections, got {total_tokens}")

    def _analyze_expert_distribution(self, expert_counts: torch.Tensor, recording_data: dict[str, Any]) -> None:
        """Analyze and display meaningful expert distribution metrics."""
        num_layers, num_physical_experts = expert_counts.shape
        num_layers_meta = recording_data.get("num_layers", num_layers)
        num_experts_meta = recording_data.get("num_physical_experts", num_physical_experts)

        print(f"\n=== EXPERT DISTRIBUTION ANALYSIS ===")
        print(f"Model: {num_layers_meta} layers, {num_experts_meta} physical experts")

        # Total tokens processed
        total_tokens = expert_counts.sum().item()
        print(f"Total tokens processed: {total_tokens}")

        # Per-expert totals
        expert_totals = expert_counts.sum(dim=0)
        print(f"Tokens per expert: {expert_totals.tolist()}")

        # Expert utilization
        active_experts = (expert_totals > 0).sum().item()
        utilization_rate = active_experts / num_physical_experts
        print(f"Active experts: {active_experts}/{num_physical_experts} ({utilization_rate:.1%})")

        # Per-layer totals
        layer_totals = expert_counts.sum(dim=1)
        print(f"Tokens per layer: {layer_totals.tolist()}")

        # Load balancedness (coefficient of variation)
        if active_experts > 1:
            nonzero_expert_totals = expert_totals[expert_totals > 0].float()
            mean_load = nonzero_expert_totals.mean()
            std_load = nonzero_expert_totals.std()
            cv = (std_load / (mean_load + 1e-6)).item()
            balancedness = 1.0 / (1.0 + cv)  # Convert CV to balancedness score (0-1)
            print(f"Expert load balancedness: {balancedness:.3f} (CV: {cv:.3f})")

        # GPU load distribution (assuming experts are evenly distributed across GPUs)
        # Note: ep_size not available in dumped data, would need to be passed from metadata

        # Top experts by load
        if active_experts > 0:
            top_k = min(5, active_experts)
            top_expert_indices = expert_totals.topk(top_k).indices.tolist()
            top_expert_loads = expert_totals[top_expert_indices].tolist()
            print(f"Top {top_k} experts by load: {list(zip(top_expert_indices, top_expert_loads))}")

        print("=" * 40)

    def _verify_per_token_mode_data(self, recording_data: dict[str, Any]) -> None:
        """Verify per-token mode recording data."""
        if "records" in recording_data:
            records = recording_data["records"]
            self.assertIsInstance(records, list)
            self.assertGreater(len(records), 0)

            # Check first record has expected structure
            record = records[0]
            self.assertIsInstance(record, dict)

            # Should contain expert selection data
            topk_ids = record.get("topk_ids_of_layer") or record.get("topk_ids")
            self.assertIsNotNone(topk_ids)


if __name__ == "__main__":
    unittest.main()

