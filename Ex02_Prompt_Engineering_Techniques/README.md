# Ex. No. 2 — Prompt Engineering Techniques for Content Generation, Reasoning and Task Automation

## Aim
To implement zero-shot, one-shot, few-shot, and chain-of-thought prompting techniques for content
generation, reasoning, and task automation using a Large Language Model.

## Objective
To understand how the structure and content of a prompt influences the output quality of an LLM,
and to practically apply different prompting strategies to solve content generation and reasoning
tasks without modifying model weights.

## Software Requirements
- Python 3.9+
- Hugging Face `transformers`
- Jupyter Notebook / VS Code

## Theory
Prompt engineering is the practice of designing the input text (prompt) given to a Large Language
Model so as to elicit the most accurate and useful response, without changing the model's
parameters. It leverages the model's in-context learning ability. Zero-shot prompting asks the
model to perform a task with no examples, relying purely on instructions. Few-shot prompting
provides example input-output pairs within the prompt so the model can infer the expected pattern.
Chain-of-Thought (CoT) prompting encourages the model to reason step-by-step before producing a
final answer, which significantly improves performance on arithmetic, logical, and multi-step
reasoning tasks.

**Note on model choice:** the script uses `google/flan-t5-base`, an instruction-tuned model,
instead of raw GPT-2. Raw GPT-2 is not instruction-tuned and mostly free-associates rather than
following an instruction or a few-shot pattern, so it does not actually demonstrate the effect of
the prompting technique. Flan-T5 follows instructions and few-shot patterns, letting the prompting
strategy be the variable under study.

## Algorithm
1. Define the task to be solved (arithmetic reasoning, content generation, classification).
2. Construct a zero-shot prompt containing only the instruction and query.
3. Construct a few-shot prompt containing 2-3 example input-output pairs followed by the query.
4. Construct a chain-of-thought prompt that asks the model to "think step by step".
5. Send each prompt to the LLM and record the response.
6. Compare the outputs of the three techniques for correctness and quality.

## How to Run
```bash
pip install -r requirements.txt
python prompt_engineering.py
```

Output of the last run is saved in `output.txt`.
