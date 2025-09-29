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

The chatbot requires API keys to access language model providers. You can set these up in two ways:

### Option 1: Using a .env file (recommended)

1. Copy the example environment file:
   ```bash
   cp .env.example .env
   ```

2. Edit the `.env` file and add your API keys:
   ```
   OPENAI_API_KEY=your_openai_api_key_here
   HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
   ```

### Option 2: Setting environment variables directly

```bash
# For OpenAI
export OPENAI_API_KEY=your_openai_api_key_here

# For Hugging Face
export HUGGINGFACEHUB_API_TOKEN=your_huggingface_token_here
```

**Security Note:** Never commit your API keys to version control. The `.env` file is included in `.gitignore` to prevent accidental commits.
