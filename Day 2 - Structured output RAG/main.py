import os 
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

#step 1: Load environment variables from .env file
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment variables. Please set it in the .env file.")

client = genai.Client(api_key=api_key)

# step 2: Define the structured output schema using Pydantic
class ConfidenceLevel(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"

class RAGResponse(BaseModel):
    answer: str = Field(
        description="The answer to the user's question."
        )
    is_answer_found: bool = Field(
        description="Indicates whether the answer was found in the knowledge base."
        )
    confidence: ConfidenceLevel = Field(
        description="Confidence level: high (explicitly stated), medium (partially stated), or low (not found)."
        )
    citations: list[str] = Field(
        description="Exact short quotes from the context that support the answer. Use an empty list [] if not found."
    )

# 3. PRIVATE KNOWLEDGE BASE (Simulated Document)
knowledge_base = """
[Section: Refund Policy]
Company: NovaTech Solutions
Customers can request a full refund within 14 days of purchase.
After 14 days, only store credit is offered.
Digital downloads are non-refundable.

[Section: Support Hours]
Monday to Friday, 9:00 AM to 6:00 PM IST.
Closed on weekends and national holidays.

[Section: Contact]
Emergency Contact: support-urgent@novatech.example.com
"""

# 4. GROUNDING RULES
system_rules = """
You are a strict customer support assistant for NovaTech Solutions.
Answer using ONLY the provided Context.
If the answer is not explicitly stated in the Context:
- Set answer to "I don't have enough information in my documents to answer that."
- Set is_answer_found to false
- Set confidence to "low"
- Set citations to an empty list []
"""

# 5. The Structed RAG FUNCTION
def ask_rag_structured(user_question: str) -> tuple[str, RAGResponse]:
    prompt = f"""
    Context: {knowledge_base}
    User Question: {user_question}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=RAGResponse,
        ),
    )

    raw_json = response.text
    parsed_result = RAGResponse.model_validate_json(raw_json)

    return raw_json, parsed_result

# 6. RUN INTERACTIVE LOOP
if __name__ == "__main__":
    print("--- NovaTech Solutions Customer Support Assistant (Structured Output) ---")
    while True:
        question = input("Please enter your question: ")
        if question.lower() in ["exit", "quit"]:
            print("Exiting the assistant. Goodbye!")
            break
        raw_json, result = ask_rag_structured(question)
        print("\nRaw JSON Response:")
        print(raw_json)


        print("\n--- Validated Python Object ---")
        print(f"Answer:       {result.answer}")
        print(f"Found in doc: {result.is_answer_found}")
        print(f"Confidence:   {result.confidence.value}")
        print(f"Citations:    {result.citations}\n")
    