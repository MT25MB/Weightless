"""Reference-free ORPO loss helpers for LoRA post-training.

ORPO pairs the supervised NLL on the chosen answer with a length-normalized
odds-ratio term that prefers the chosen completion over the rejected one. It
needs no reference model: both log-probabilities come from the same weights,
so CPU-offloaded training keeps a single model in memory.

Torch is imported lazily: the offline test suite installs only the lightweight
dependencies and skips these tests when torch is absent.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

# A log-probability of exactly 0 means probability 1; the odds term needs p < 1.
LOG_PROB_CLAMP = 1e-6
REJECTED_KEYS = (
    "rejected_input_ids",
    "rejected_labels",
    "rejected_attention_mask",
)


def build_orpo_example(
    prompt_ids: list[int],
    chosen_ids: list[int],
    rejected_ids: list[int],
    eos_id: int | None,
    max_seq_len: int,
) -> dict[str, list[int]]:
    """Prompt-masked chosen/rejected pair that fits the sequence guard.

    The prompt is trimmed from the left until ``prompt + chosen + rejected``
    (plus both EOS) fits ``max_seq_len``; completions are never truncated.
    """
    if not chosen_ids or not rejected_ids:
        raise ValueError("both completions need at least one target token")
    chosen_tail = chosen_ids + ([eos_id] if eos_id is not None else [])
    rejected_tail = rejected_ids + ([eos_id] if eos_id is not None else [])
    prompt = list(prompt_ids)
    while len(prompt) + len(chosen_tail) + len(rejected_tail) > max_seq_len:
        if not prompt:
            raise ValueError(
                "completions do not fit max_seq_len: "
                f"{len(chosen_tail)} + {len(rejected_tail)} > {max_seq_len}"
            )
        prompt.pop(0)
    chosen = prompt + chosen_tail
    rejected = prompt + rejected_tail
    return {
        "input_ids": chosen,
        "labels": [-100] * len(prompt) + chosen_tail,
        "attention_mask": [1] * len(chosen),
        "rejected_input_ids": rejected,
        "rejected_labels": [-100] * len(prompt) + rejected_tail,
        "rejected_attention_mask": [1] * len(rejected),
    }


def batch_mode(batch: dict) -> str:
    """Classify a batch: ``orpo``, ``sft_only`` or a malformed ``mixed`` one."""
    present = [key in batch for key in REJECTED_KEYS]
    if all(present):
        return "orpo"
    if any(present):
        return "mixed"
    return "sft_only"


def collate_orpo(
    batch: list[dict[str, list[int]]], pad_id: int = 0
) -> dict[str, torch.Tensor]:
    """Pad chosen and rejected sequences to one width with masked labels."""
    import torch

    width = max(
        max(len(item["input_ids"]), len(item["rejected_input_ids"]))
        for item in batch
    )

    def padded(key: str, value: int) -> torch.Tensor:
        return torch.tensor(
            [item[key] + [value] * (width - len(item[key])) for item in batch],
            dtype=torch.long,
        )

    return {
        "input_ids": padded("input_ids", pad_id),
        "labels": padded("labels", -100),
        "attention_mask": padded("attention_mask", 0),
        "rejected_input_ids": padded("rejected_input_ids", pad_id),
        "rejected_labels": padded("rejected_labels", -100),
        "rejected_attention_mask": padded("rejected_attention_mask", 0),
    }


def completion_logprobs(
    logits: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Per-sequence mean log-probability over non-masked target tokens.

    Prompt and padding tokens are -100 in ``labels``; the mean over the
    remaining tokens keeps the score independent of completion length.
    """
    import torch

    shifted = labels[:, 1:]
    mask = shifted != -100
    token_logprobs = torch.gather(
        torch.log_softmax(logits[:, :-1].float(), dim=-1),
        2,
        shifted.masked_fill(~mask, 0).unsqueeze(-1),
    ).squeeze(-1)
    return (token_logprobs * mask).sum(1) / mask.sum(1).clamp(min=1)


def compute_orpo_loss(
    chosen_logprobs: torch.Tensor,
    rejected_logprobs: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """SFT NLL on chosen plus the odds-ratio preference term.

    ``log_odds = logit(p_chosen) - logit(p_rejected)`` and the preference term
    is ``-log sigmoid(log_odds)``. The odds term uses clamped values (p < 1);
    the NLL uses the raw log-probabilities so a probability-1 case cannot zero
    its gradient.
    """
    import torch

    if chosen_logprobs.ndim != 1 or rejected_logprobs.ndim != 1:
        raise ValueError("log-probabilities must be one-dimensional")
    if (
        chosen_logprobs.shape != rejected_logprobs.shape
        or chosen_logprobs.numel() == 0
    ):
        raise ValueError("chosen and rejected log-probabilities must align and be non-empty")
    if not torch.isfinite(chosen_logprobs).all() or not torch.isfinite(
        rejected_logprobs
    ).all():
        raise ValueError("non-finite log-probabilities")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not 0.0 <= beta < float("inf"):
        raise ValueError(f"beta must be finite and >= 0, got {beta!r}")

    chosen = chosen_logprobs.clamp(max=-LOG_PROB_CLAMP)
    rejected = rejected_logprobs.clamp(max=-LOG_PROB_CLAMP)
    log_odds = (chosen - rejected) - (
        torch.log(-torch.expm1(chosen)) - torch.log(-torch.expm1(rejected))
    )
    sft_loss = -chosen_logprobs.mean()
    orpo_loss = -torch.nn.functional.logsigmoid(log_odds).mean()
    metrics = {
        "sft_loss": sft_loss.detach(),
        "orpo_loss": orpo_loss.detach(),
        "preference_margin": (chosen_logprobs - rejected_logprobs).mean().detach(),
        "log_odds": log_odds.mean().detach(),
    }
    return sft_loss + beta * orpo_loss, metrics
