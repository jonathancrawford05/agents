"""
Simple two-agent conversation using AG2 with Ollama
"""
import os
from dotenv import load_dotenv
from autogen import ConversableAgent

# Load environment variables
load_dotenv()

# Configure Ollama LLM using dictionary format (compatible with all AG2 versions)
prompt_price_per_1k, completion_token_price_per_1k = 0.0, 0.0  # Ollama is free to use locally
llm_config = {
    "config_list": [{
        "model": os.getenv("OLLAMA_MODEL", "llama3.2"),
        "base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        "api_key": "ollama",  # Ollama doesn't need a real key
        "api_type": "openai",  # Ollama uses OpenAI-compatible API
        "price" : [prompt_price_per_1k, completion_token_price_per_1k]
    }],
    "temperature": 0.7
}

def main():
    """Run a simple conversation between a student and tutor agent"""
    
    print("🤖 Initializing AG2 agents with Ollama...\n")
    
    # Create student agent
    student = ConversableAgent(
        name="student",
        system_message="You are a curious student who asks clear, concise questions about AI and machine learning.",
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=3
    )
    
    # Create tutor agent
    tutor = ConversableAgent(
        name="tutor",
        system_message="You are a helpful tutor who provides clear, concise explanations about AI and machine learning. Keep responses brief and educational.",
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=3
    )
    
    # Start conversation
    print("📚 Starting conversation...\n")
    chat_result = student.initiate_chat(
        recipient=tutor,
        message="Can you explain what a neural network is in simple terms?",
        max_turns=4,
        summary_method="reflection_with_llm"
    )
    
    # Print summary
    print("\n" + "="*60)
    print("💡 CONVERSATION SUMMARY:")
    print("="*60)
    print(chat_result.summary)

if __name__ == "__main__":
    main()
