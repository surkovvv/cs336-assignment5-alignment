import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel

def get_model_and_tokenizer(model_id_or_dir: str, device: str):
    model = AutoModelForCausalLM.from_pretrained(
        model_id_or_dir,
        device_map=device,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager" if device=='cpu' else "flash_attention_2",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id_or_dir)
    return model, tokenizer


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizer
):
    if len(prompt_strs) != len(output_strs):
        raise ValueError
    
    batch_size = len(prompt_strs)
    max_size = 0
    concated_tokens_batch = []
    prompt_lens = []
    output_lens = []
    for idx in range(batch_size):
        prompt_tokens = tokenizer.encode(prompt_strs[idx], add_special_tokens=False)
        output_tokens = tokenizer.encode(output_strs[idx], add_special_tokens=False)
        concated_tokens = prompt_tokens + output_tokens

        max_size = max(max_size, len(concated_tokens))
        prompt_lens.append(len(prompt_tokens))
        output_lens.append(len(output_tokens))
        concated_tokens_batch.append(concated_tokens)

    pad_id = tokenizer.pad_token_id 
    padded_batch = [
        tokens + [pad_id] * (max_size - len(tokens))
        for tokens in concated_tokens_batch
    ]
    response_mask_list = []
    for i in range(batch_size):
        pad_len = max_size - (prompt_lens[i] + output_lens[i])
        row_mask = [0] * prompt_lens[i] + [1] * output_lens[i] + [0] * pad_len
        response_mask_list.append(row_mask)

    response_mask = torch.tensor(response_mask_list, dtype=torch.long)[:, 1:]
    concated_token_ids = torch.tensor(padded_batch, dtype=torch.long)

    input_ids = concated_token_ids[:, :-1]
    labels = concated_token_ids[:, 1:]

    return_dict = {
        "input_ids": input_ids,
        "labels": labels,
        "response_mask": response_mask
    }

    return return_dict


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool = False
):
    logits = model(input_ids).logits
    log_probs = F.log_softmax(logits, dim=-1)
    selected_log_probs = torch.gather(
        log_probs,
        dim = -1,
        index=labels.unsqueeze(-1)
    ).squeeze(-1)

    result_dict = {
        "log_probs": selected_log_probs
    }

    if return_token_entropy:
        probs = torch.exp(log_probs)
        token_entropy = -torch.sum(log_probs * probs, dim=-1)
        result_dict["token_entropy"] = token_entropy

    return result_dict
    