# AG2 (AutoGen) Multi-Agent System with Ollama

A multi-agent AI system built with AG2 (formerly AutoGen) using Ollama for local LLM inference.

## Overview

This project demonstrates how to build multi-agent AI workflows using AG2 with Ollama as the LLM provider. Unlike traditional OpenAI-based setups, this runs entirely locally using Ollama's OpenAI-compatible API.

## Prerequisites

- Python 3.11+
- Poetry (Python dependency manager)
- Ollama installed and running locally

### Install Ollama

```bash
# macOS
brew install ollama

# Or download from: https://ollama.ai
```

### Install Poetry

```bash
curl -sSL https://install.python-poetry.org | python3 -
```

## Installation

1. **Clone or navigate to the project:**
```bash
cd /Users/family_crawfords/projects/claude-mcp/agents
```

2. **Install dependencies with Poetry:**
```bash
poetry install
```

Or add dependencies manually:
```bash
poetry add ag2 python-dotenv
```

3. **Start Ollama service:**
```bash
ollama serve
```

4. **Pull a model (in another terminal):**
```bash
ollama pull llama3.2
# or try: llama3, mistral, codellama, etc.
```

## Configuration

### Basic AG2 + Ollama Setup

```python
import os
from autogen import ConversableAgent
from dotenv import load_dotenv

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

# Create an agent
agent = ConversableAgent(
    name="assistant",
    llm_config=llm_config,
    system_message="You are a helpful assistant.",
    human_input_mode="NEVER"
)
```

## Usage Examples

### Simple Two-Agent Conversation

```python
import os
from autogen import ConversableAgent
from dotenv import load_dotenv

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

# Create two agents
student = ConversableAgent(
    name="student",
    system_message="You are a curious student who asks questions.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

tutor = ConversableAgent(
    name="tutor",
    system_message="You are a helpful tutor with clear explanations.",
    llm_config=llm_config,
    human_input_mode="NEVER"
)

# Start conversation
chat_result = student.initiate_chat(
    recipient=tutor,
    message="Can you explain what a neural network is?",
    max_turns=2
)
```

### Multi-Agent Group Chat

```python
from autogen import ConversableAgent, GroupChat, GroupChatManager

# Create specialized agents
planner = ConversableAgent(
    name="planner",
    system_message="You create project plans.",
    llm_config=llm_config
)

reviewer = ConversableAgent(
    name="reviewer",
    system_message="You review plans and suggest improvements.",
    llm_config=llm_config
)

manager_agent = ConversableAgent(
    name="manager",
    system_message="You coordinate tasks and make final decisions.",
    llm_config=llm_config,
    is_termination_msg=lambda x: "APPROVED" in x.get("content", "").upper()
)

# Setup group chat
groupchat = GroupChat(
    agents=[manager_agent, planner, reviewer],
    speaker_selection_method="auto"
)

chat_manager = GroupChatManager(
    name="chat_manager",
    groupchat=groupchat,
    llm_config=llm_config
)

# Start collaborative workflow
manager_agent.initiate_chat(
    recipient=chat_manager,
    message="Create a simple project plan for building a chatbot.",
    max_turns=6
)
```

## Project Structure

```
agents/
├── README.md
├── pyproject.toml      # Poetry configuration
├── poetry.lock         # Dependency lock file
└── examples/           # Example scripts (to be added)
```

## Available Ollama Models

Check available models:
```bash
ollama list
```

Popular models to try:
- `llama2` - General purpose
- `llama3` - Latest Llama model
- `mistral` - Efficient and capable
- `codellama` - Code generation
- `phi` - Small and fast

Pull a model:
```bash
ollama pull <model-name>
```

## Key Differences: Ollama vs OpenAI

| Feature | OpenAI | Ollama |
|---------|--------|--------|
| **Cost** | Pay per token | Free (runs locally) |
| **Privacy** | Data sent to cloud | Fully private/local |
| **Speed** | Network dependent | Local GPU/CPU |
| **Setup** | API key required | Install + model download |
| **Base URL** | https://api.openai.com/v1 | http://localhost:11434/v1 |

## Troubleshooting

### Ollama not responding
```bash
# Check if Ollama is running
curl http://localhost:11434/v1/models

# Restart Ollama
killall ollama
ollama serve
```

### Model not found
```bash
# List available models
ollama list

# Pull the model you need
ollama pull llama3.2
```

### Slow responses
- Use smaller models (phi, mistral-7b)
- Ensure Ollama has GPU access
- Reduce context length in agent config

## Resources

- [AG2 Documentation](https://microsoft.github.io/autogen/)
- [Ollama Documentation](https://ollama.ai/docs)
- [AG2 GitHub](https://github.com/ag2ai/ag2)
- [Ollama Models](https://ollama.ai/library)

## Based On

This project uses concepts from the AutoGen healthcare chatbot tutorial, adapted for local Ollama deployment.

## License

MIT

## Disclaimer

This is an educational project. Any AI-generated advice (especially medical or financial) should not be considered professional guidance.
