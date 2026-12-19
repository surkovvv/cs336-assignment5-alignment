"""Serve the assignment's inference model behind Modal proxy authentication."""

import getpass
import os
import re
import sys
from urllib.error import HTTPError

import modal


MODEL_ID = "allenai/OLMo-2-0425-1B"
PORT = 666
STARTUP_TIMEOUT = 600

app = modal.App("cs336-olmo-vllm")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("vllm==0.19.1")
    .add_local_python_source(
        "cs336_alignment",
        ignore=lambda path: path.name not in {"__init__.py", "modal_vllm.py", "vllm_utils.py"},
    )
)


@app.function(
    image=image,
    gpu=os.environ.get("CS336_VLLM_GPU", "A100"),
    max_containers=1,
    startup_timeout=STARTUP_TIMEOUT,
)
@modal.web_server(port=PORT, startup_timeout=STARTUP_TIMEOUT, requires_proxy_auth=True)
def serve():
    from cs336_alignment.vllm_utils import start_server

    start_server(
        model_id=MODEL_ID,
        host="0.0.0.0",
        port=PORT,
        gpu=0,
        seed=666,
        load_format="auto",
        logging_level="INFO",
        enable_weight_sync=False,
    )


def _proxy_headers(*, prompt: bool = False) -> dict[str, str]:
    token_id = os.environ.get("MODAL_PROXY_TOKEN_ID", "").strip()
    token_secret = os.environ.get("MODAL_PROXY_TOKEN_SECRET", "").strip()
    if prompt or not re.fullmatch(r"wk-[A-Za-z0-9_-]+", token_id) or not re.fullmatch(
        r"ws-[A-Za-z0-9_-]+", token_secret
    ):
        if not sys.stdin.isatty():
            raise SystemExit("Set MODAL_PROXY_TOKEN_ID (wk-…) and MODAL_PROXY_TOKEN_SECRET (ws-…).")
        token_id = getpass.getpass("Modal Proxy Token ID (wk-…): ").strip()
        token_secret = getpass.getpass("Modal Proxy Token Secret (ws-…): ").strip()
    if not re.fullmatch(r"wk-[A-Za-z0-9_-]+", token_id) or not re.fullmatch(
        r"ws-[A-Za-z0-9_-]+", token_secret
    ):
        raise SystemExit("Enter the Proxy Token ID and Secret from Modal → Settings → Proxy Tokens.")
    return {"Modal-Key": token_id, "Modal-Secret": token_secret}


@app.local_entrypoint()
def smoke():
    from cs336_alignment.vllm_utils import generate_completions, wait_for_server

    headers = _proxy_headers()
    base_url = serve.get_web_url()
    print(f"Waiting for {base_url}", flush=True)
    for attempt in range(2):
        try:
            wait_for_server(base_url, process=None, timeout=STARTUP_TIMEOUT, headers=headers)
            break
        except HTTPError as error:
            if error.code not in (401, 403):
                raise
            message = (
                f"Modal rejected the Proxy Token (HTTP {error.code}). Use the ID and Secret from the same token "
                "in the workspace and environment selected for this run."
            )
            if attempt == 1 or not sys.stdin.isatty():
                raise SystemExit(message) from None
            print(message, file=sys.stderr)
            headers = _proxy_headers(prompt=True)

    completions = generate_completions(
        vllm_base_url=base_url,
        model_id=MODEL_ID,
        prompts=["The capital of Serbia is"],
        sampling_params={"temperature": 0.0, "max_tokens": 12, "n": 1, "seed": 666},
        headers=headers,
    )
    print(completions[0])
