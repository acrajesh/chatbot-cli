# Chatbot CLI

A simple command-line interface chatbot built with LangChain that supports multiple language model backends.

## Features

- Supports OpenAI and Hugging Face model backends
- Maintains conversation history in a local file
- Simple and easy-to-use command-line interface

## Requirements

- Python 3.7+
- LangChain
- OpenAI API key (for OpenAI backend)
- Hugging Face API token (for Hugging Face backend)

## Usage

```bash
# Using OpenAI backend (default)
python chatbot_cli.py

# Using Hugging Face backend
python chatbot_cli.py --backend hf

# Specifying a custom model
python chatbot_cli.py --backend openai --model gpt-4
python chatbot_cli.py --backend hf --model mistralai/Mistral-7B-Instruct-v0.1
```

## Environment Variables

Set the following environment variables before running:

- For OpenAI: `OPENAI_API_KEY`
- For Hugging Face: `HUGGINGFACEHUB_API_TOKEN`
