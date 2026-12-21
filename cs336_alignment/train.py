from __future__ import annotations

import argparse
import pathlib
import random
import tomllib
from typing import TYPE_CHECKING

import torch
from torch.optim import AdamW
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.eval import load_prompted_data
from cs336_alignment.grpo import grpo_train_step
from cs336_alignment.vllm_utils import VLLMServer

if TYPE_CHECKING:
    import wandb

DEFAULT_CONFIG = pathlib.Path(__file__).with_name("grpo_config.toml")


def init(
    model_id: str,
    train_data_path: pathlib.Path,
    test_data_path: pathlib.Path,
    prompt_path: pathlib.Path,
    optimizer_config: dict,
    seed: int = 666,
):
    import wandb

    inference_server = VLLMServer(
        model_id=model_id,
        seed=seed,
    )
    inference_server.start()
    wandb_logger = wandb.init(
        project="cs336-assignment5",
        group="grpo-olmo1b-gsm8k-r1-zero",
        name=f"seed-{seed}",
        config={"seed": seed},
    )
    
    train_set = load_prompted_data(train_data_path, prompt_path)
    test_set = load_prompted_data(test_data_path, prompt_path)

    train_gpu = "cuda:0"  # vLLM uses GPU 1 by default.
    model, tokenizer = get_model_and_tokenizer(model_id, train_gpu)
    inference_server.init_weight_sync(str(model.device))
    optimizer = AdamW(model.parameters(), **optimizer_config)

    return inference_server, wandb_logger, train_set, test_set, model, tokenizer, optimizer


def run_validation(
        test_set: list[dict], 
        inference_server: VLLMServer, 
        sampling_params, 
        batch_size: int
    ):
    prompts = []
    gts = []
    for example in test_set:
        prompts.append(example["formatted_item"])
        gts.append(example["answer"].rsplit("####", 1)[-1].strip())
    
    val_sampling_params = sampling_params.copy()
    val_sampling_params["n"] = 1
    completions = inference_server.generate_completions(prompts, val_sampling_params, batch_size)

    rewards = []
    completion_lenghts = []
    for completion, gt in zip(completions, gts):
        rewards.append(r1_zero_reward_fn(completion.text, gt))
        completion_lenghts.append(len(completion.token_ids))

    return rewards, completion_lenghts


def train_loop(
    inference_server: VLLMServer,
    logger: wandb.Run,
    train_set: list[dict[str, str]],
    test_set: list[dict[str, str]],
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    optimizer: torch.optim.Optimizer,
    train_config: dict,
    sampling_params: dict,
) -> None:
    seed = train_config["seed"]
    rng = random.Random(seed)

    shuffled_train = train_set.copy()
    shuffled_test = test_set.copy()

    rng.shuffle(shuffled_train)
    rng.shuffle(shuffled_test)

    shuffled_train = shuffled_train[: train_config["n_train_examples"]]
    shuffled_test = shuffled_test[: train_config["n_val_examples"]]

    group_size = train_config["group_size"]
    rollout_batch_size = train_config["rollout_batch_size"]
    prompts_per_rollout = rollout_batch_size // group_size
    num_rollout_steps = train_config["num_rollout_steps"]
    if num_rollout_steps * prompts_per_rollout > len(shuffled_train):
        raise ValueError("The configured rollout steps require more train examples than are available.")

    for step in range(num_rollout_steps):
        # sync policy
        inference_server.sync_policy_weights(model)
        # run validation
        if step % 10 == 0:
            rewards, completion_lenghts = run_validation(shuffled_test, inference_server, sampling_params, batch_size=group_size)
            logger.log(
                {
                    "val/reward": sum(r["reward"] for r in rewards) / len(rewards),
                    "val/format_reward": sum(r["format_reward"] for r in rewards) / len(rewards),
                    "val/avg_response_length": sum(completion_lenghts) / len(completion_lenghts),
                },
                step=step+1,
            )
        
        # produce training rollouts
        start = step * prompts_per_rollout
        shuffled_train_batch = shuffled_train[start : start + prompts_per_rollout]
        prompts_to_rollout = [
            el["formatted_item"] for el in
            shuffled_train_batch
        ]
        rollouts = inference_server.generate_completions(
            prompts=prompts_to_rollout, 
            sampling_params=sampling_params,
        )
        # repeat prompts and gts
        repeated_prompts = [
            prompt
            for prompt in prompts_to_rollout
            for _ in range(group_size)
        ]
        repeated_ground_truths = [
            record["answer"].rsplit("####", 1)[-1].strip()
            for record in shuffled_train_batch
            for _ in range(group_size)
        ]
        # do train step
        loss, stats_dict = grpo_train_step(
            model,
            tokenizer,
            optimizer,
            gradient_accumulation_steps=train_config["gradient_accumulation_steps"],
            max_grad_norm=train_config["max_grad_norm"],
            reward_fn=r1_zero_reward_fn,
            repeated_prompts=repeated_prompts,
            rollout_responses=[rollout.text for rollout in rollouts],
            repeated_ground_truths=repeated_ground_truths,
            group_size=group_size,
            # Reward normalization
            # baseline: Literal["mean", "none"] = "mean",
            # advantage_eps: float = 1e-6,
            # advantage_normalizer: Literal["std", "none", "mean"] = "std",
            # # Importance reweighting and clipping
            # importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
            # old_log_probs: torch.Tensor | None = None,
            # cliprange: float | None = None,
            # # Loss normalization
            # loss_normalization: Literal["sequence", "constant"] = "sequence",
            # normalization_constant: int | None = None,
        )
        logger.log(
            {
                "train/loss": loss.item(),
                "train/prompts_seen": (step + 1) * prompts_per_rollout,
                "train/rollouts_generated": (step + 1) * rollout_batch_size,
            },
            step=step+1,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train OLMo on GSM8K with on-policy GRPO.")
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-id", default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--train-data-path", type=pathlib.Path, default=pathlib.Path("data/gsm8k/train.jsonl"))
    parser.add_argument("--test-data-path", type=pathlib.Path, default=pathlib.Path("data/gsm8k/test.jsonl"))
    parser.add_argument(
        "--prompt-path", type=pathlib.Path, default=pathlib.Path("cs336_alignment/prompts/r1_zero.prompt")
    )
    parser.add_argument("--seed", type=int, help="Override the seed in [train].")
    args = parser.parse_args()

    with args.config.open("rb") as config_file:
        config = tomllib.load(config_file)
    train_config = config["train"]
    sampling_params = config["sampling"]
    seed = train_config["seed"] if args.seed is None else args.seed
    train_config["seed"] = seed

    rollout_batch_size = train_config["rollout_batch_size"]
    group_size = train_config["group_size"]
    if rollout_batch_size != train_config["train_batch_size"]:
        parser.error("This on-policy loop requires rollout_batch_size == train_batch_size.")
    if group_size <= 0 or rollout_batch_size <= 0 or rollout_batch_size % group_size != 0:
        parser.error("rollout_batch_size must be positive and divisible by group_size.")

    sampling_params.update(n=group_size, seed=seed)
    is_r1_prompt = args.prompt_path.name.startswith("r1")
    if is_r1_prompt:
        sampling_params.setdefault("stop", ["</answer>"])
    if "stop" in sampling_params:
        sampling_params["include_stop_str_in_output"] = is_r1_prompt

    server, logger, train_set, test_set, model, tokenizer, optimizer = init(
        model_id=args.model_id,
        train_data_path=args.train_data_path,
        test_data_path=args.test_data_path,
        prompt_path=args.prompt_path,
        optimizer_config=config["optimizer"],
        seed=seed,
    )
    train_loop(
        server,
        logger,
        train_set,
        test_set[: train_config["n_val_examples"]],
        model,
        tokenizer,
        optimizer,
        train_config,
        sampling_params,
    )
