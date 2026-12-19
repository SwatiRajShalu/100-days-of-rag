# Day 1: Zero-Framework Naive RAG

## 🎯 Goal
Build a foundational Retrieval-Augmented Generation (RAG) script from scratch using pure Python and the official `google-genai` SDK—without any orchestration frameworks—to understand system grounding and hallucination control.

## 🧠 Key Concepts Learned
1. **Open-Book vs. Closed-Book AI:** Injecting private context directly into the prompt so the LLM answers from provided data rather than memorized training data.
2. **System Grounding:** Using `system_instruction` to enforce strict boundaries (refusing to answer when information is missing).
3. **Hallucination Control:** Setting `temperature=0.0` to minimize randomness and keep responses factual and deterministic.
4. **Secure Authentication:** Loading `GEMINI_API_KEY` from a gitignored `.env` file using `python-dotenv` and initializing the `genai.Client` object.

## 🏛️ Architecture
```text
[Private Knowledge Base] + [User Question]
                 │
                 ▼
   [Prompt + System Grounding Rules]
                 │
                 ▼
  [Gemini 2.5 Flash (temperature=0.0)]
                 │
                 ▼
         [Grounded Answer]