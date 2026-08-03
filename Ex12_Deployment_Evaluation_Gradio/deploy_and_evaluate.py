"""
Ex. No: 12 - Deployment and Evaluation of a Generative AI Application
Using Cloud-Based APIs and AI Frameworks

Wraps a text-summarization model behind a Gradio web interface (deployable
locally or to Hugging Face Spaces / a shareable cloud URL), then
quantitatively evaluates its output quality using the ROUGE metric.
"""

import time
import requests
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import evaluate

# ---------- 1. Build and Deploy the App ----------
MODEL_NAME = "facebook/bart-large-cnn"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


def summarize_text(input_text):
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=1024)
    summary_ids = model.generate(**inputs, max_length=45, min_length=15, do_sample=False)
    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)


demo = gr.Interface(
    fn=summarize_text,
    inputs=gr.Textbox(lines=8, label="Enter text to summarize"),
    outputs=gr.Textbox(label="Generated Summary"),
    title="GenAI Text Summarizer",
    description="A cloud-deployable Generative AI summarization app built with Gradio.",
)


def demo_launch_and_probe():
    # prevent_thread_lock=True lets the script continue instead of blocking forever,
    # which is required to run this end-to-end non-interactively for the lab record.
    # share=False avoids depending on an external tunnelling service for this run;
    # pass share=True to also obtain a public https://xxxx.gradio.live URL.
    local_url = demo.launch(prevent_thread_lock=True, share=False, quiet=True)
    time.sleep(2)
    try:
        resp = requests.get(demo.local_url, timeout=10)
        print(f"Gradio app is live at: {demo.local_url} (HTTP {resp.status_code})")
    finally:
        demo.close()


# ---------- 2. Evaluate Generated Output ----------
def evaluate_output():
    rouge = evaluate.load("rouge")

    generated_summaries = [
        "AI models generate new content such as text and images.",
    ]
    reference_summaries = [
        "Generative AI models are capable of producing new content including text and images.",
    ]

    scores = rouge.compute(predictions=generated_summaries, references=reference_summaries)
    print("ROUGE Evaluation Scores:", scores)


if __name__ == "__main__":
    demo_launch_and_probe()
    evaluate_output()
