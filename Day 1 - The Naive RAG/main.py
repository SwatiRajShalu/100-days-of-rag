#imports and security check 

import os 
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables from .env file
load_dotenv(dotenv_path=r"C:\Users\swati\Downloads\100-days-of-rag\.env")
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment variables. Please set it in the .env file.")

# Initialize the Gemini Client(our connection to Google's AI services)
client = genai.Client(api_key=api_key)

# PART B : Our Private Knowledge Base (The "Book")

knowledge_base = """
Company: NovaTech Solutions
Refund Policy: Customers can request a full refund within 14 days of purchase.
After 14 days, only store credit is offered. Digital downloads are non-refundable.
Support Hours: Monday to Friday, 9:00 AM to 6:00 PM IST.
Emergency Contact: support-urgent@novatech.example.com
"""

#Part C: Grounding Rules (Stopping Hallucinations)

system_rules = """
You are a strict customer support assistant for NovaTech Solutions.
Answer the user's question using ONLY the provided Context.
If the answer is not explicitly stated in the Context, reply with:
"I don't have enough information in my documents to answer that."
Do not guess or use outside knowledge.
"""

# Part D: The RAG "Sandwich" & Calling the Model
def ask_rag(user_question: str) -> str:
    prompt = f"""
     Context: {knowledge_base}
     User Question: {user_question}
    """
    # Send to Gemini
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            system_instruction=system_rules,
        )
    )
    return response.text

if __name__ == "__main__":
    print("--- NovaTech Solutions Customer Support Assistant ---")
    while True:
        question = input("Please enter your question: ")
        if question.lower() in ["exit", "quit"]:
            print("Exiting the assistant. Goodbye!")
            break
        answer = ask_rag(question)
        print(f"Answer: {answer}\n")