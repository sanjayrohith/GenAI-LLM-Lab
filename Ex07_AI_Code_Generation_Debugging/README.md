# Ex. No. 7 — AI-Powered Code Generation and Debugging Assistant

## Aim
To develop an AI-powered assistant that generates code from natural-language descriptions and
helps identify/fix bugs in existing code using a pre-trained code-generation model.

## Objective
To understand how transformer models trained on source-code corpora (code LLMs) can automate
code generation, code explanation, and debugging tasks.

## Software Requirements
- Python 3.9+
- Hugging Face `transformers`
- Pre-trained model: `Salesforce/codegen-350M-mono` (or OpenAI Codex/GPT API)

## Theory
Code-generation LLMs (e.g. CodeGen, StarCoder, Codex) are transformer decoder models pre-trained
on large corpora of source code and natural-language comments. Given a natural-language
instruction or a partial code snippet as prompt, the model predicts the most likely continuation,
effectively "writing" code. For debugging, the buggy code along with an instruction (e.g. "Fix
the bug in this function") is passed as the prompt; the model uses patterns learned from millions
of code examples to suggest corrected code or explain the likely cause of the error. Such AI
coding assistants (similar in spirit to GitHub Copilot) significantly speed up software
development by automating boilerplate code writing and initial debugging.

## Algorithm
1. Load a pre-trained code-generation model and its tokenizer.
2. Provide a natural-language instruction describing the required function.
3. Generate code using the model and display the output.
4. Provide a snippet of buggy code with an explicit "fix the bug" instruction.
5. Generate the corrected code using the model.
6. Compare the buggy and fixed versions to verify correctness.

## How to Run
```bash
pip install -r requirements.txt
python code_assistant.py
```

Output of the last run is saved in `output.txt`.

## Note
CodeGen-350M-mono is a small code model; its raw completions are not always perfectly correct
(unlike a large hosted Codex/GPT model). `output.txt` contains the model's genuine output from an
actual run, which is a realistic — not idealised — demonstration of the technique.
