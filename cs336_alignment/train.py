from __future__ import annotations

import argparse
import pathlib
import random
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.optim import AdamW
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from cs336_alignment.checkpoint import get_model_and_tokenizer
from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.eval import load_prompted_data
from cs336_alignment.grpo import grpo_train_step
from cs336_alignment.vllm_utils import VLLMCompletion, VLLMServer

if TYPE_CHECKING:
    import wandb

DEFAULT_CONFIG = pathlib.Path(__file__).with_name("grpo_config.toml")


@dataclass(frozen=True)
class TrackedTrainQuestion:
    group_idx: int
    question: str
    ground_truth: str


def tracked_group_rows(
    group: TrackedTrainQuestion,
    completions: list[VLLMCompletion],
    rewards: Iterable[tuple[float, float]],
    tokenizer: PreTrainedTokenizerBase,
    *,
    optimizer_step: int,
    source: str,
) -> list[list]:
    rows = []
    for rollout_idx, (completion, (reward, format_reward)) in enumerate(zip(completions, rewards, strict=True)):
        reasoning, closing_tag, _ = completion.text.partition("</think>")
        reasoning_tokens = None
        if closing_tag:
            reasoning = reasoning.strip().removeprefix("<think>").strip()
            reasoning_tokens = len(tokenizer.encode(reasoning, add_special_tokens=False))
        rows.append([
            group.group_idx, optimizer_step, source, rollout_idx, reward, format_reward,
            reasoning_tokens, group.question, group.ground_truth, completion.text,
        ])
    return rows


def init(
    model_id: str,
    train_data_path: pathlib.Path,
    test_data_path: pathlib.Path,
    prompt_path: pathlib.Path,
    optimizer_config: dict,
    seed: int = 666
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
        name=f"seed-{seed}-lr-{optimizer_config['lr']}",
        config={"seed": seed, "lr": optimizer_config['lr']},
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
    completions_to_log = []

    for idx, (completion, gt) in enumerate(zip(completions, gts, strict=True)):
        reward_dict = r1_zero_reward_fn(completion.text, gt)
        rewards.append(reward_dict)
        completion_lenghts.append(len(completion.token_ids))

        completions_to_log.append({
            "example_idx": idx,
            "question": test_set[idx]["question"],
            "ground_truth": gt,
            "completion_text": completion.text,
            "reward": reward_dict["reward"],
            "format_reward": reward_dict["format_reward"],
        })

    return rewards, completion_lenghts, completions_to_log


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
    import wandb

    seed = train_config["seed"]
    rng = random.Random(seed)

    shuffled_train = train_set.copy()
    shuffled_test = test_set.copy()

    rng.shuffle(shuffled_train)
    random.Random(42).shuffle(shuffled_test)  # to keep validation questions fixed across training seeds

    shuffled_train = shuffled_train[: train_config["n_train_examples"]]
    shuffled_test = shuffled_test[: train_config["n_val_examples"]]

    group_size = train_config["group_size"]
    rollout_batch_size = train_config["rollout_batch_size"]
    prompts_per_rollout = rollout_batch_size // group_size
    num_rollout_steps = train_config["num_rollout_steps"]
    if num_rollout_steps * prompts_per_rollout > len(shuffled_train):
        raise ValueError("The configured rollout steps require more train examples than are available.")

    val_example_history = []
    pending_val_examples = []
    val_example_indices = None
    val_example_columns = [
        "example_idx", "optimizer_step", "reward", "format_reward", "ground_truth", "question", "completion_text",
    ]
    tracked_groups: dict[str, TrackedTrainQuestion] = {}
    tracked_rows = []
    last_train_example_log_step = -40
    for step in range(num_rollout_steps):
        # sync policy
        inference_server.sync_policy_weights(model)
        # run validation
        if step % 10 == 0:
            rewards, completion_lenghts, completions_to_log = run_validation(shuffled_test, inference_server, sampling_params, batch_size=group_size)
            val_metrics = {
                "val/reward": sum(r["reward"] for r in rewards) / len(rewards),
                "val/format_reward": sum(r["format_reward"] for r in rewards) / len(rewards),
                "val/avg_response_length": sum(completion_lenghts) / len(completion_lenghts),
            }
            pending_val_examples.append((step, completions_to_log))
            if step > 0 and val_example_indices is None:
                first_success = next((i for i, row in enumerate(completions_to_log) if row["reward"] == 1.0), None)
                if first_success is not None:
                    val_example_indices = range(first_success, min(first_success + 8, len(completions_to_log)))

            if val_example_indices is not None:
                for evaluation_step, rows in pending_val_examples:
                    val_example_history.extend(
                        {**rows[index], "optimizer_step": evaluation_step} for index in val_example_indices
                    )
                pending_val_examples.clear()
                val_metrics["val/examples"] = wandb.Table(
                    columns=val_example_columns,
                    data=[[row[column] for column in val_example_columns] for row in val_example_history],
                )
            logger.log(val_metrics, step=step)

        if step % 10 == 0 and tracked_groups:
            probe_rollouts = inference_server.generate_completions(
                prompts=list(tracked_groups), sampling_params=sampling_params,
            )
            if len(probe_rollouts) != len(tracked_groups) * group_size:
                raise RuntimeError("Expected one full rollout group per tracked question.")
            for index, group in enumerate(tracked_groups.values()):
                group_start = index * group_size
                group_rollouts = probe_rollouts[group_start : group_start + group_size]
                scores = [r1_zero_reward_fn(rollout.text, group.ground_truth) for rollout in group_rollouts]
                tracked_rows.extend(tracked_group_rows(
                    group, group_rollouts, ((score["reward"], score["format_reward"]) for score in scores),
                    tokenizer, optimizer_step=step, source="probe",
                ))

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
            return_token_entropy=True,
        )
        rollout_rewards = stats_dict["rollout_rewards"].tolist()
        rollout_format_rewards = stats_dict["rollout_format_rewards"].tolist()
        success_count = rollout_rewards.count(1.0)
        metrics = {
            "train/loss": loss.item(),
            "train/prompts_seen": (step + 1) * prompts_per_rollout,
            "train/rollouts_generated": (step + 1) * rollout_batch_size,
            "train/success_count": success_count,
            "train/success_rate": success_count / rollout_batch_size,
            "train/reward": sum(r for r in rollout_rewards) / len(rollout_rewards),
            "train/format_reward": sum(r for r in rollout_format_rewards) / len(rollout_format_rewards),
        }
        for key in ("entropy", "grad_norm"):
            if key in stats_dict:
                metrics[f"train/{key}"] = float(stats_dict[key])

        table_indices = {}
        if step > 0 and step - last_train_example_log_step >= 40 and success_count:
            first_successful_group = rollout_rewards.index(1.0) // group_size
            group_end = min(first_successful_group + 2, len(shuffled_train_batch))
            table_indices["train/examples"] = range(first_successful_group * group_size, group_end * group_size)
            last_train_example_log_step = step

        if len(tracked_groups) < 4:
            for index, record in enumerate(shuffled_train_batch):
                prompt = record["formatted_item"]
                group_start = index * group_size
                group_end = group_start + group_size
                group_rewards = rollout_rewards[group_start:group_end]
                if prompt in tracked_groups or 0.0 not in group_rewards or 1.0 not in group_rewards:
                    continue
                group = TrackedTrainQuestion(
                    group_idx=len(tracked_groups),
                    question=record["question"],
                    ground_truth=repeated_ground_truths[group_start],
                )
                tracked_groups[prompt] = group
                tracked_rows.extend(tracked_group_rows(
                    group, rollouts[group_start:group_end],
                    zip(group_rewards, rollout_format_rewards[group_start:group_end], strict=True),
                    tokenizer, optimizer_step=step, source="train",
                ))
                if len(tracked_groups) == 4:
                    break

        if step % 10 == 0 and tracked_rows:
            metrics["train/mixed_reward_groups"] = wandb.Table(
                columns=[
                    "group_idx", "optimizer_step", "source", "rollout_idx", "reward", "format_reward",
                    "reasoning_tokens", "question", "ground_truth", "completion_text",
                ],
                data=tracked_rows.copy(),
            )

        for key, indices in table_indices.items():
            rows = []
            for index in indices:
                question_index, rollout_index = divmod(index, group_size)
                rows.append([
                    shuffled_train_batch[question_index]["question"],
                    repeated_ground_truths[index],
                    rollout_index,
                    rollouts[index].text,
                    rollout_rewards[index],
                    rollout_format_rewards[index],
                ])
            metrics[key] = wandb.Table(
                columns=["question", "ground_truth", "rollout_idx", "completion_text", "reward", "format_reward"],
                data=rows,
            )
        logger.log(metrics, step=step)

    # final eval
    inference_server.sync_policy_weights(model)
    rewards, completion_lenghts, completions_to_log = run_validation(shuffled_test, inference_server, sampling_params, batch_size=group_size)
    val_metrics = {
        "val/reward": sum(r["reward"] for r in rewards) / len(rewards),
        "val/format_reward": sum(r["format_reward"] for r in rewards) / len(rewards),
        "val/avg_response_length": sum(completion_lenghts) / len(completion_lenghts),
    }
    pending_val_examples.append((step, completions_to_log))
    if step > 0 and val_example_indices is None:
        first_success = next((i for i, row in enumerate(completions_to_log) if row["reward"] == 1.0), None)
        if first_success is not None:
            val_example_indices = range(first_success, min(first_success + 8, len(completions_to_log)))

    if val_example_indices is not None:
        for evaluation_step, rows in pending_val_examples:
            val_example_history.extend(
                {**rows[index], "optimizer_step": evaluation_step} for index in val_example_indices
            )
        pending_val_examples.clear()
        val_metrics["val/examples"] = wandb.Table(
            columns=val_example_columns,
            data=[[row[column] for column in val_example_columns] for row in val_example_history],
        )
    logger.log(val_metrics, step=step + 1)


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
    parser.add_argument("--lr", type=float, help="Override the learning rate in [optimizer].")
    args = parser.parse_args()

    with args.config.open("rb") as config_file:
        config = tomllib.load(config_file)
    train_config = config["train"]
    optimizer_config = config["optimizer"]
    sampling_params = config["sampling"]
    seed = train_config["seed"] if args.seed is None else args.seed
    train_config["seed"] = seed
    if args.lr is not None:
        optimizer_config["lr"] = args.lr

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
        optimizer_config=optimizer_config,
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
