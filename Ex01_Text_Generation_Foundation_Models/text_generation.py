"""
Ex. No: 1 - Text Generation Using Pre-Trained Foundation Models

Generates coherent text continuations from a prompt using the pre-trained
GPT-2 foundation model, demonstrating sampling-based decoding
(temperature, top-k, top-p / nucleus sampling).
"""

from transformers import pipeline, set_seed


def main():
    # 1. Load the pre-trained GPT-2 text-generation pipeline
    generator = pipeline("text-generation", model="gpt2")
    set_seed(42)

    # 2. Input prompt
    prompt = "Artificial Intelligence will transform the future of"

    # 3. Generate text using sampling-based decoding
    outputs = generator(
        prompt,
        max_new_tokens=60,
        num_return_sequences=2,
        temperature=0.8,
        top_k=50,
        top_p=0.95,
        do_sample=True,
    )

    # 4. Display and analyse the generated output
    print(f"Prompt: {prompt}\n")
    for i, out in enumerate(outputs, 1):
        print(f"--- Generated Text {i} ---")
        print(out["generated_text"])
        print()


if __name__ == "__main__":
    main()
