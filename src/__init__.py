"""ConsteLLMation — Zero-quantization raw-BF16 pure accelerator for fine-grained MoE LLMs."""

from __future__ import annotations

import logging
import warnings

__version__ = "0.5.2"


class _DropNoisyThirdPartyFilter(logging.Filter):
    """Filter out harmless third-party fallback warnings that clutter interactive output."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        if "chunk_gated_delta_rule" in msg or "falling back to its reference PyTorch implementation" in msg:
            return False
        if "pip install sacremoses" in msg:
            return False
        return True


def suppress_noisy_third_party_warnings() -> None:
    """Suppress known harmless transformers/sacremoses startup warnings without hiding real errors."""
    warnings.filterwarnings("ignore", message=r".*sacremoses.*", category=UserWarning)
    warnings.filterwarnings("ignore", message=r".*chunk_gated_delta_rule.*")
    flt = _DropNoisyThirdPartyFilter()
    for name in (
        "transformers.integrations.hub_kernels",
        "transformers.models.qwen4_moe.modeling_qwen4_moe",
        "transformers.models.marian.tokenization_marian",
        "transformers",
    ):
        lgr = logging.getLogger(name)
        if not any(isinstance(f, _DropNoisyThirdPartyFilter) for f in lgr.filters):
            lgr.addFilter(flt)


suppress_noisy_third_party_warnings()
