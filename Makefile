export SEED ?= 666
export LR ?=

.PHONY: help run-experiment

help:
	@printf '%s\n' 'make run-experiment SEED=666 [LR=2e-5]  Run GRPO on Modal'

run-experiment:
	@printf '%s\n' \
		'import os' \
		'import modal' \
		'from cs336_alignment.modal_utils import app, run_command' \
		'' \
		'seed = str(int(os.environ["SEED"]))' \
		'lr = os.environ["LR"]' \
		'command = [' \
		'    "python", "-u", "-m", "cs336_alignment.train",' \
		'    "--config", "cs336_alignment/grpo_config.toml",' \
		'    "--seed", seed,' \
		']' \
		'if lr:' \
		'    command.extend(["--lr", lr])' \
		'with modal.enable_output(), app.run(environment_name="main"):' \
		'    run_command.remote(command)' \
		| uv run --locked python -
