"""
Multi-agent healthcare consultation system using AG2 with Ollama
Based on the AutoMed concept from the AutoGen tutorial
"""
import os
from dotenv import load_dotenv
from autogen import ConversableAgent, GroupChat, GroupChatManager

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

def create_healthcare_agents():
    """Create specialized healthcare AI agents"""
    
    print("🤖 Initializing healthcare agents with Ollama...\n")
    # Patient agent (initiates conversation)
    patient = ConversableAgent(
        name="patient",
        system_message="You describe symptoms and medical concerns clearly and concisely.",
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=1  # Only speaks once to start
    )
    
    # Diagnosis agent
    diagnosis = ConversableAgent(
        name="diagnosis_agent",
        system_message="""You are a medical diagnosis assistant. Analyze symptoms and provide:
        1. Possible conditions (2-3 max)
        2. Key differentiating factors
        Keep responses concise and structured. Respond only once.""",
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=1,  # Prevents looping
        description="Analyzes symptoms and suggests possible diagnoses"
    )
    
    # Pharmacy agent
    pharmacy = ConversableAgent(
        name="pharmacy_agent",
        system_message="""You are a pharmacy advisor. Based on the diagnosis, recommend:
        1. Over-the-counter medications
        2. Home remedies
        3. Important warnings
        Keep advice practical and brief. Respond only once.""",
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=1,  # Prevents looping
        description="Recommends medications and remedies"
    )
    
    # Consultation advisor
    advisor = ConversableAgent(
        name="consultation_advisor",
        system_message="""You are a medical consultation advisor. Review the diagnosis and treatment, then:
        1. Determine urgency (low/medium/high)
        2. Recommend if doctor visit is needed
        3. Provide next steps
        IMPORTANT: End your response with exactly 'CONSULTATION_COMPLETE' on a new line.""",
        llm_config=llm_config,
        human_input_mode="NEVER",
        max_consecutive_auto_reply=1,  # Only responds once
        is_termination_msg=lambda x: "CONSULTATION_COMPLETE" in x.get("content", "").upper() or "TERMINATE" in x.get("content", "").upper(),
        description="Evaluates if professional medical care is needed"
    )
    
    return patient, diagnosis, pharmacy, advisor

def run_consultation(symptoms: str):
    """Run a healthcare consultation with multiple AI agents"""
    
    print("🏥 AutoMed: Multi-Agent Healthcare Consultation")
    print("="*60)
    print(f"📋 Symptoms: {symptoms}\n")
    
    # Create agents
    patient, diagnosis, pharmacy, advisor = create_healthcare_agents()
    
    # Create group chat with strict limits
    groupchat = GroupChat(
        agents=[diagnosis, pharmacy, advisor],
        messages=[],
        max_round=3,  # Only 3 rounds: diagnosis -> pharmacy -> advisor
        speaker_selection_method="round_robin",
        allow_repeat_speaker=False  # Prevents same agent speaking twice
    )
    
    # Create manager
    manager = GroupChatManager(
        name="healthcare_manager",
        groupchat=groupchat,
        llm_config=llm_config
    )
    
    # Start consultation
    print("🩺 Starting consultation...\n")
    result = patient.initiate_chat(
        recipient=manager,
        message=f"I am experiencing {symptoms}. Can you help me understand what might be wrong and what I should do?",
        max_turns=4  # Limited turns to prevent loops
    )
    
    print("\n" + "="*60)
    print("✅ Consultation complete!")
    print("="*60)

def main():
    """Main function to run the healthcare chatbot"""
    
    print("\n🤖 Welcome to AutoMed - AI Healthcare Consultation System")
    print("⚠️  DISCLAIMER: This is for educational purposes only.")
    print("    Always consult a qualified healthcare professional.\n")
    
    # Example consultation
    symptoms = input("🩺 Please describe your symptoms: ").strip()
    
    if not symptoms:
        symptoms = "persistent headache, fatigue, and mild fever for 3 days"
        print(f"Using example: {symptoms}\n")
    
    run_consultation(symptoms)

if __name__ == "__main__":
    main()
