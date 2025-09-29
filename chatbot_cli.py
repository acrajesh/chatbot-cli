import os
import argparse
import sys
from dotenv import load_dotenv
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
from langchain_community.chat_message_histories import FileChatMessageHistory

# Load environment variables from .env file if it exists
load_dotenv()

def build_llm(backend: str, model: str):
    if backend == "openai":
        from langchain_openai import ChatOpenAI
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("Error: OPENAI_API_KEY environment variable not found.")
            print("Please set your OpenAI API key using one of these methods:")
            print("1. Create a .env file with: OPENAI_API_KEY=your_api_key")
            print("2. Set the environment variable: export OPENAI_API_KEY=your_api_key")
            sys.exit(1)
        return ChatOpenAI(model=model, temperature=0.7)
    elif backend == "hf":
        from langchain_huggingface import HuggingFaceHub
        token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
        if not token:
            print("Error: HUGGINGFACEHUB_API_TOKEN environment variable not found.")
            print("Please set your Hugging Face API token using one of these methods:")
            print("1. Create a .env file with: HUGGINGFACEHUB_API_TOKEN=your_token")
            print("2. Set the environment variable: export HUGGINGFACEHUB_API_TOKEN=your_token")
            sys.exit(1)
        return HuggingFaceHub(
            repo_id=model,
            model_kwargs={"temperature": 0.7, "max_length": 512}
        )
    else:
        raise ValueError("backend must be 'openai' or 'hf'")

def build_chatbot(llm):
    template = (
        "You are a concise, helpful assistant.\n"
        "Conversation so far:\n{history}\n\n"
        "User: {input}\nAssistant:"
    )
    prompt = PromptTemplate(input_variables=["history","input"], template=template)
    history_file = "chat_history.json"
    chat_history = FileChatMessageHistory(history_file)
    memory = ConversationBufferMemory(chat_memory=chat_history, return_messages=False)
    return ConversationChain(llm=llm, memory=memory, prompt=prompt, verbose=False)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["openai","hf"], default="openai")
    ap.add_argument("--model", default=None,
                    help="OpenAI default=gpt-4o-mini; HF default=HuggingFaceH4/zephyr-7b-beta")
    args = ap.parse_args()

    default_model = "gpt-4o-mini" if args.backend=="openai" else "HuggingFaceH4/zephyr-7b-beta"
    llm = build_llm(args.backend, args.model or default_model)
    chat = build_chatbot(llm)

    print(f"Chatbot ready ({args.backend}:{args.model or default_model}). Ctrl+C to exit.")
    try:
        while True:
            user = input("\nYou: ").strip()
            if not user: 
                continue
            reply = chat.predict(input=user)
            print(f"Bot: {reply}")
    except KeyboardInterrupt:
        print("\nBye!")

if __name__ == "__main__":
    main()

