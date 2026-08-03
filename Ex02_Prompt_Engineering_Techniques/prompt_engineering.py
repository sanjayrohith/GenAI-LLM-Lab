"""
Ex. No: 2 - Prompt Engineering Techniques for Content Generation,
Reasoning and Task Automation

Implements zero-shot, few-shot, and chain-of-thought (CoT) prompting on a
single Large Language Model to compare how prompt structure affects output
quality for classification and arithmetic-reasoning tasks.

Model: google/flan-t5-base (instruction-tuned text2text model). An
instruction-tuned model is used instead of raw GPT-2 because it actually
follows instructions / few-shot patterns, which is what prompt engineering
techniques are designed to steer -- this lets the technique itself (not the
model's lack of instruction-tuning) be the variable under study.
"""

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "google/flan-t5-base"


def generate(tokenizer, model, prompt, max_new_tokens=60):
    inputs = tokenizer(prompt, return_tensors="pt")
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # 1. Zero-shot prompt: instruction + query only, no examples
    zero_shot_prompt = (
        "Classify the sentiment of this review as Positive or Negative: "
        "'The product quality is excellent!'"
    )

    # 2. Few-shot prompt: 2-3 example input-output pairs followed by the query
    few_shot_prompt = """Review: 'I loved this movie, it was fantastic.'
Sentiment: Positive

Review: 'The service was slow and disappointing.'
Sentiment: Negative

Review: 'The product quality is excellent!'
Sentiment:"""

    # 3. Chain-of-Thought prompt: ask the model to reason step by step
    cot_prompt = """Q: A shop had 15 apples. It sold 6 and then received 10 more. How many apples now?
A: Let's think step by step. 15 - 6 = 9. 9 + 10 = 19. The answer is 19.

Q: A library had 120 books. It lent out 45 and bought 30 new books. How many books now?
A: Let's think step by step."""

    prompts = [
        ("Zero-shot", zero_shot_prompt),
        ("Few-shot", few_shot_prompt),
        ("Chain-of-Thought", cot_prompt),
    ]

    for name, p in prompts:
        response = generate(tokenizer, model, p, max_new_tokens=60)
        print(f"=== {name} ===")
        print(f"Prompt:\n{p}\n")
        print(f"Response: {response}")
        print()


if __name__ == "__main__":
    main()
