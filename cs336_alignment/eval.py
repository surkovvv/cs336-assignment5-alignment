# берем айдишник сервера
# формируем данные: нужен датасет + промпт
# получаем комплишены, сохраняем их
# грейдим комплишены, определяем их корзинку, сохраняем
# оцениваем качество overall(какое-то среднее по всем оцененным поди)
import argparse
import json
import os
import pathlib
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from cs336_alignment.vllm_utils import generate_completions, wait_for_server


def create_eval_data_sample(question: str, prompt: str):
    return prompt.format(question, question=question)


def read_jsonl_data(data_path: pathlib.Path):
    with data_path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def create_set_for_evaluation(data_path: pathlib.Path, prompt_path: pathlib.Path):
    prompt = prompt_path.read_text(encoding="utf-8")
    data = read_jsonl_data(data_path)

    for el in data:
        el["formatted_item"] = create_eval_data_sample(el["question"], prompt)

    return data


def run_completions(
    base_url_vllm: str,
    model_id: str,
    prompts: list[str],
    sampling_params: dict,
    batch_size: int | None = None,
    *,
    startup_timeout: int = 600,
):
    headers = {
        "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
        "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
    }

    print(f"Waiting for vLLM to serve {len(prompts)} prompts", flush=True)
    wait_for_server(base_url_vllm, process=None, timeout=startup_timeout, headers=headers)

    last_progress_step = 0

    def report_progress(completed: int, total: int) -> None:
        nonlocal last_progress_step
        progress_step = completed * 20 // total
        if progress_step > last_progress_step:
            print(f"Generation: {completed}/{total} prompts ({completed / total:.0%})", flush=True)
            last_progress_step = progress_step

    completions = generate_completions(
        vllm_base_url=base_url_vllm,
        model_id=model_id,
        prompts=prompts,
        sampling_params=sampling_params,
        headers=headers,
        batch_size=batch_size,
        on_batch_complete=report_progress,
    )
    return completions


def eval_data(
    base_url_vllm: str,
    model_id: str,
    data_path: pathlib.Path,
    prompt_path: pathlib.Path,
    *,
    output_dir: pathlib.Path = pathlib.Path("outputs"),
    completions_save_path: pathlib.Path | None = None,
    final_save_path: pathlib.Path | None = None,
    batch_size: int = 2,
    temperature: float = 1.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    n: int = 1,
    seed: int = 666,
    stop: list[str] | None = None,
    startup_timeout: int = 600,
):
    if n < 1:
        raise ValueError("n must be positive.")

    explicit_paths = [path for path in (completions_save_path, final_save_path) if path is not None]
    if len({path.resolve() for path in explicit_paths}) != len(explicit_paths):
        raise ValueError("Completion and final output paths must be distinct.")
    for path in explicit_paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Output already exists: {path}")

    is_r1_prompt = prompt_path.name.startswith("r1")
    sampling_params = {
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "n": n,
        "seed": seed,
    }
    if stop is not None or is_r1_prompt:
        sampling_params["stop"] = stop if stop is not None else ["</answer>"]
        sampling_params["include_stop_str_in_output"] = is_r1_prompt

    eval_set = create_set_for_evaluation(data_path, prompt_path)
    if not eval_set:
        raise ValueError(f"No examples found in {data_path}.")
    prompts = [eval_example["formatted_item"] for eval_example in eval_set]
    if completions_save_path is None or final_save_path is None:
        prompt_output_dir = output_dir / prompt_path.stem
        prompt_output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        run_dir = pathlib.Path(tempfile.mkdtemp(prefix=f"{timestamp}-", dir=prompt_output_dir))
        completions_save_path = completions_save_path or run_dir / "completions.jsonl"
        final_save_path = final_save_path or run_dir / "eval.json"

    completions_save_path.parent.mkdir(parents=True, exist_ok=True)
    final_save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Completions output: {completions_save_path}", flush=True)
    print(f"Graded output: {final_save_path}", flush=True)
    completions = run_completions(
        base_url_vllm, model_id, prompts, sampling_params, batch_size, startup_timeout=startup_timeout
    )
    expected_count = len(eval_set) * n
    if len(completions) != expected_count:
        raise RuntimeError(f"Expected {expected_count} completions, got {len(completions)}.")

    records = []
    with completions_save_path.open("x", encoding="utf-8") as f:
        for index, completion in enumerate(completions):
            prompt_index, generation_index = divmod(index, n)
            record = {
                **eval_set[prompt_index],
                "prompt_index": prompt_index,
                "generation_index": generation_index,
                "completion": asdict(completion),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            records.append(record)

    print(f"Grading {len(records)} completions", flush=True)
    grader = r1_zero_reward_fn if is_r1_prompt else question_only_reward_fn
    bucket_counts = {1: 0, 2: 0, 3: 0}
    for record in records:
        ground_truth = record["answer"].rsplit("####", 1)[-1].strip()
        reward = grader(record["completion"]["text"], ground_truth)
        if reward["format_reward"] == 0:
            bucket = 3
        elif reward["answer_reward"] == 0:
            bucket = 2
        else:
            bucket = 1
        record["bucket"] = bucket
        record.update(reward)
        bucket_counts[bucket] += 1

    summary = {
        "num_prompts": len(eval_set),
        "num_completions": len(records),
        "bucket_counts": bucket_counts,
        "accuracy": bucket_counts[1] / len(records),
    }
    run_info = {
        "model_id": model_id,
        "data_path": str(data_path),
        "prompt_path": str(prompt_path),
        "batch_size": batch_size,
        "sampling_params": sampling_params,
    }
    with final_save_path.open("x", encoding="utf-8") as f:
        json.dump({"run": run_info, "summary": summary, "results": records}, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate and grade math answers with a vLLM endpoint.",
        argument_default=argparse.SUPPRESS,
    )
    parser.add_argument("--base-url-vllm", required=True, help="vLLM base URL, without /v1")
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--data-path", required=True, type=pathlib.Path, help="Dataset JSONL")
    parser.add_argument(
        "--prompt-path",
        dest="prompt_paths",
        required=True,
        action="extend",
        nargs="+",
        type=pathlib.Path,
        help="Prompt templates in run order (may be specified multiple times)",
    )
    parser.add_argument("--output-dir", type=pathlib.Path, help="Root for per-prompt run directories (default: outputs)")
    parser.add_argument("--completions-save-path", type=pathlib.Path, help="Explicit path for raw generations JSONL")
    parser.add_argument("--final-save-path", type=pathlib.Path, help="Explicit path for graded results and summary JSON")
    parser.add_argument("--batch-size", type=int, help="Prompts per HTTP request (default: 2)")
    parser.add_argument("--temperature", type=float, help="Sampling temperature (default: 1.0)")
    parser.add_argument("--top-p", type=float, help="Nucleus sampling threshold (default: 1.0)")
    parser.add_argument("--max-tokens", type=int, help="Maximum new tokens per completion (default: 512)")
    parser.add_argument("--n", type=int, help="Completions per prompt (default: 1)")
    parser.add_argument("--seed", type=int, help="Sampling seed (default: 666)")
    parser.add_argument("--stop", action="append", help="Stop string, repeat for multiple strings")
    parser.add_argument("--startup-timeout", type=int, help="Seconds to wait for vLLM (default: 600)")
    args = vars(parser.parse_args())
    prompt_paths = args.pop("prompt_paths")
    if len(prompt_paths) > 1 and {"completions_save_path", "final_save_path"}.intersection(args):
        parser.error("Use --output-dir for multiple prompts so each run has its own output paths.")

    for index, prompt_path in enumerate(prompt_paths, start=1):
        print(f"[{index}/{len(prompt_paths)}] Prompt: {prompt_path}", flush=True)
        eval_data(prompt_path=prompt_path, **args)
