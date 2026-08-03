# Ex. No. 1 — Text Generation Using Pre-Trained Foundation Models

## Aim
To develop a text generation application using a pre-trained foundation model (GPT-2) with the
Hugging Face Transformers library.

## Objective
To understand how pre-trained foundation models generate coherent text from a given prompt, and
to explore decoding strategies such as greedy search, sampling, and top-k / top-p (nucleus)
sampling that control the quality and diversity of generated text.

## Software Requirements
- Python 3.9+
- Hugging Face `transformers` (`pip install transformers`)
- PyTorch (`pip install torch`)

## Theory
A foundation model is a large neural network pre-trained on massive amounts of text data in a
self-supervised manner. GPT-2 is a decoder-only transformer trained to predict the next token in
a sequence given all previous tokens. Text generation feeds a prompt into the model, which computes
a probability distribution over the vocabulary for the next token. Greedy decoding always picks the
highest-probability token, while sampling-based methods (temperature, top-k, top-p) introduce
controlled randomness for more natural, diverse text.

## Algorithm
1. Install and import the `transformers` library.
2. Load a pre-trained text-generation pipeline with a chosen foundation model (GPT-2).
3. Provide an input prompt string.
4. Set generation parameters — `max_length`, `num_return_sequences`, `temperature`, `top_k`, `top_p`.
5. Call the pipeline on the prompt to generate text.
6. Display and analyse the generated output.

## How to Run
```bash
pip install -r requirements.txt
python text_generation.py
```

Output of the last run is saved in `output.txt`.
