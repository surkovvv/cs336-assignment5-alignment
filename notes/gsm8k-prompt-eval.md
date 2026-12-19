# GSM8K prompt evaluation

OLMo-2-0425-1B, GSM8K test set, 1,319 questions per prompt. Bucket counts below are ordered as correct and parseable, parseable but scored wrong, and format check failed.

- **Question only — 0.61% accuracy (8 / 540 / 771).** The model often put `\boxed{}` around intermediate values or examples. A parseable box was a weak signal that the model had marked its final answer.
- **R1 Zero, zero-shot — 0.08% (1 / 588 / 730).** The model often mixed reasoning with the answer or misused the `<think>` and `<answer>` tags. Even when the format check passed, the answer field sometimes contained extra reasoning.
- **R1 Zero, three-shot — 20.85% (275 / 948 / 96).** The examples made the response structure much more consistent. Manual inspection still found plausible-looking reasoning with arithmetic or logic errors.

Three-shot prompting reduced R1 format failures from 730 to 96. The 948 parseable answers scored wrong leave room to improve reasoning and answer accuracy through training. These scores combine reasoning, answer extraction, and format compliance.

## Correct numbers in bucket 2

We extracted the reference number after `####` and checked for its normalized value anywhere in the completion, then in the fragment the grader scored. The counts were **82 / 2** for question only, **115 / 98** for R1 Zero zero-shot, and **134 / 15** for R1 Zero three-shot (anywhere / scored fragment). A match can be an intermediate value or refer to the wrong quantity, so these counts cannot be added to accuracy.

- **Question only, `prompt_index=799`.** The model ends with `The answer is: 4`, which matches the reference. The grader reads the boxed expression `(3 \times 2) - (2 \times 1)` and scores it wrong.
- **R1 Zero, zero-shot, `prompt_index=168`.** The model gives `<answer> Jimmy has $18 </answer>` for reference `18`. The tagged answer passes the format check, but the grader rejects the full sentence with its currency symbol.
- **R1 Zero, three-shot, `prompt_index=438`.** The model gives `<answer> per serving is $2.00 </answer>` for reference `2`. The amount is correct, but the grader rejects the phrase containing it.
