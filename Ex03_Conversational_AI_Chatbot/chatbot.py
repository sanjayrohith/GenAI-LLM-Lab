"""
Ex. No: 3 - Conversational AI Chatbot Using Transformer-Based Language Models

Builds a multi-turn conversational chatbot using the transformer-based
DialoGPT-medium model. Chat history is concatenated (as token ids) with each
new user turn so the model retains context across the conversation.

Run modes:
    python chatbot.py            -> scripted demo conversation (non-interactive,
                                     used to produce output.txt)
    python chatbot.py --interactive -> type turns yourself at the >> User: prompt
"""

import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "microsoft/DialoGPT-medium"

# Scripted turns used for the non-interactive demo run
DEMO_TURNS = [
    "Hi, how are you?",
    "What can you help me with?",
    "Tell me something interesting about AI.",
]


def run_chat(turns, tokenizer, model):
    chat_history_ids = None
    for step, user_input in enumerate(turns):
        print(f">> User: {user_input}")

        new_input_ids = tokenizer.encode(
            user_input + tokenizer.eos_token, return_tensors="pt"
        )
        bot_input_ids = (
            torch.cat([chat_history_ids, new_input_ids], dim=-1)
            if chat_history_ids is not None
            else new_input_ids
        )

        chat_history_ids = model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,
            top_k=50,
            top_p=0.9,
        )

        response = tokenizer.decode(
            chat_history_ids[:, bot_input_ids.shape[-1]:][0],
            skip_special_tokens=True,
        )
        print(f"Bot: {response}\n")


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

    print("Chatbot ready! Type 'quit' to exit.\n")

    if "--interactive" in sys.argv:
        chat_history_ids = None
        while True:
            user_input = input(">> User: ")
            if user_input.lower() == "quit":
                break
            new_input_ids = tokenizer.encode(
                user_input + tokenizer.eos_token, return_tensors="pt"
            )
            bot_input_ids = (
                torch.cat([chat_history_ids, new_input_ids], dim=-1)
                if chat_history_ids is not None
                else new_input_ids
            )
            chat_history_ids = model.generate(
                bot_input_ids,
                max_length=1000,
                pad_token_id=tokenizer.eos_token_id,
                do_sample=True,
                top_k=50,
                top_p=0.9,
            )
            response = tokenizer.decode(
                chat_history_ids[:, bot_input_ids.shape[-1]:][0],
                skip_special_tokens=True,
            )
            print(f"Bot: {response}")
    else:
        run_chat(DEMO_TURNS, tokenizer, model)


if __name__ == "__main__":
    main()
