import torch
from typing import Callable, Literal
from transformers import PreTrainedModel, PreTrainedTokenizer
from torch.optim import Optimizer
from torch.nn.utils import clip_grad_norm_

from cs336_alignment.checkpoint import tokenize_prompt_and_output, get_response_log_probs

def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str]
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    raw_rewards = []
    format_rewards = []
    for rollout, gt in zip(rollout_responses, repeated_ground_truths):
        reward_dict = reward_fn(rollout, gt)
        raw_rewards.append(reward_dict["reward"])
        format_rewards.append(reward_dict["format_reward"])
    
    stat_dict = {
        "mean_total_reward": sum(raw_rewards) / len(raw_rewards),
        "mean_format_reward": sum(format_rewards) / len(format_rewards),
        "format_rewards": torch.tensor(format_rewards),
    }

    return torch.tensor(raw_rewards), stat_dict


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std"
) -> tuple[torch.Tensor, dict[str, float]]:
    reshaped_rewards = torch.reshape(raw_rewards, (-1, group_size))
    if baseline == "mean":
        mu = reshaped_rewards.mean(dim=-1, keepdim=True)
    else:
        raise NotImplementedError

    if advantage_normalizer == "std":
        normalizer = torch.std(reshaped_rewards - mu, dim=-1, keepdim=True) + advantage_eps
    else:
        raise NotImplementedError

    advantages = ((reshaped_rewards - mu) / normalizer).flatten()

    return advantages, {}


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    if raw_rewards_or_advantages.ndim == 1:
        raw_rewards_or_advantages = raw_rewards_or_advantages.unsqueeze(-1)

    per_token_loss = -raw_rewards_or_advantages * policy_log_probs

    return per_token_loss, {}


def aggregate_loss_across_minibatch(
    per_token_policy_gradient_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None
) -> torch.Tensor:
    
    if loss_normalization == "sequence":
        loss = ((per_token_policy_gradient_loss * mask).sum(dim=-1) / mask.sum(dim=-1)).mean(dim=0)
    else:
        raise NotImplementedError

    return loss


def grpo_train_step(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    optimizer: Optimizer,
    gradient_accumulation_steps: int,
    max_grad_norm: float | None,
    reward_fn: Callable[[str, str], dict[str, float]],
    repeated_prompts: list[str],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
    group_size: int,
    # Reward normalization
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
    # Importance reweighting and clipping
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    # Loss normalization
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
    return_token_entropy: bool = False
) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
    batch_size = len(repeated_prompts) // group_size
    micro_batch_size = batch_size // gradient_accumulation_steps

    micro_batch_losses = []
    micro_batch_rewards = []
    micro_batch_format_rewards = []
    logging_dict = {}
    entropy_sum = 0.0
    response_token_count = 0

    for i in range(gradient_accumulation_steps):
        repeated_prompts_microbatch_flatten = repeated_prompts[i * micro_batch_size * group_size: (i + 1) * micro_batch_size* group_size]
        rollout_responses_microbatch_flatten = rollout_responses[i * micro_batch_size* group_size: (i + 1) * micro_batch_size* group_size]
        repeated_ground_truths_mictobatch_flatten = repeated_ground_truths[i * micro_batch_size* group_size: (i + 1) * micro_batch_size* group_size]

        tokenized_input = tokenize_prompt_and_output(repeated_prompts_microbatch_flatten, rollout_responses_microbatch_flatten, tokenizer)
        tokenized_input = {key: value.to(model.device) for key, value in tokenized_input.items()}
        generation_mask = tokenized_input["response_mask"]

        response_log_probs_dict = get_response_log_probs(model, tokenized_input["input_ids"], labels=tokenized_input["labels"], return_token_entropy=return_token_entropy)
        policy_log_probs = response_log_probs_dict["log_probs"].to(model.device)
        if return_token_entropy:
            token_entropy = response_log_probs_dict["token_entropy"].detach()
            entropy_sum = entropy_sum + token_entropy.masked_fill(~generation_mask.bool(), 0).sum(dtype=torch.float32)
            response_token_count = response_token_count + generation_mask.sum()

        rollout_rewards, rewards_dict = compute_rollout_rewards(reward_fn, rollout_responses_microbatch_flatten, repeated_ground_truths_mictobatch_flatten)
        micro_batch_rewards.append(rollout_rewards)
        micro_batch_format_rewards.append(rewards_dict["format_rewards"])
        rollout_rewards = rollout_rewards.to(model.device)

        advantages, advantages_dict = compute_group_normalized_rewards(rollout_rewards, group_size, baseline, advantage_eps, advantage_normalizer)
        advantages = advantages.to(model.device)

        per_token_loss, loss_dict = compute_policy_gradient_loss(advantages, policy_log_probs, importance_reweighting_method, old_log_probs, cliprange, generation_mask)
        
        microbatch_loss = aggregate_loss_across_minibatch(per_token_loss, generation_mask, loss_normalization, normalization_constant)

        if loss_normalization == "sequence":
            microbatch_loss *= micro_batch_size / batch_size
        else:
            raise NotImplementedError
        
        microbatch_loss.backward()
        micro_batch_losses.append(microbatch_loss)
    
    if max_grad_norm is not None:
        logging_dict["grad_norm"] = clip_grad_norm_(model.parameters(), max_grad_norm)
    
    optimizer.step()
    optimizer.zero_grad()

    logging_dict["rollout_rewards"] = torch.cat(micro_batch_rewards)
    logging_dict["rollout_format_rewards"] = torch.cat(micro_batch_format_rewards)
    if return_token_entropy:
        logging_dict["entropy"] = entropy_sum / response_token_count.clamp_min(1)

    return sum([loss.detach() for loss in micro_batch_losses]), logging_dict
