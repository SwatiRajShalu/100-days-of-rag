# Day 2: Structured Output RAG

## 🎯 Goal
Upgrade the Day 1 Naive RAG script from free-form text responses to **strict, machine-readable JSON outputs** validated with **Pydantic**—returning the answer, whether it was found in the document, a constrained confidence level, and exact source citations.

## 🧠 Key Concepts Learned
1. **Why Structured Outputs Matter:** Free-form text is readable for humans but fragile for applications. JSON lets downstream code reliably read fields (e.g., routing `is_answer_found == False` to a human agent).
2. **Pydantic Schemas (`BaseModel`):** Defining an output blueprint via single inheritance from `BaseModel`, using type hints (`str`, `bool`, `list[str]`) and `Field(description=...)` metadata that guides the model.
3. **Constrained Choices (`str, Enum`):** Using multiple inheritance (`class ConfidenceLevel(str, Enum)`) to lock the confidence score strictly to `"high"`, `"medium"`, or `"low"`.
4. **Dual API Configuration:** Passing both `response_mime_type="application/json"` (enforces raw JSON format) and `response_schema=RAGResponse` (enforces exact keys, types, and enum values).
5. **Parsing & Defense-in-Depth Validation:** Reading raw JSON text from `response.text` and converting it into a verified Python object with `RAGResponse.model_validate_json(raw_json)`.
6. **Portable `.env` Paths:** Replacing hardcoded paths with `Path(__file__).resolve().parents[2] / ".env"` so the script runs cleanly across machines and working directories.

## 🏛️ Architecture
1. **Input:** Private knowledge base + user question + strict system grounding rules
2. **Request Config:** `gemini-2.5-flash` (`temperature=0.0`), `response_mime_type="application/json"`, and `response_schema=RAGResponse`
3. **Response:** Raw JSON string returned via `response.text`
4. **Validation:** `RAGResponse.model_validate_json(raw_json)` validates types/enums and builds a typed Python object
5. **Output:** Deterministic access to `.answer`, `.is_answer_found`, `.confidence.value`, and `.citations`

## 📋 Output Schema (`RAGResponse`)
| Field | Type | Purpose |
| :--- | :--- | :--- |
| `answer` | `str` | Grounded answer based strictly on the provided context |
| `is_answer_found` | `bool` | `True` if explicitly stated in the context, `False` otherwise |
| `confidence` | `ConfidenceLevel` | Enum restricted to `"high"`, `"medium"`, or `"low"` |
| `citations` | `list[str]` | Exact supporting quotes from context (`[]` if not found) |

## 🛠️ Tech Stack
* **Language:** Python 3
* **LLM:** Google Gemini (`gemini-2.5-flash`) via `google-genai`
* **Validation:** `pydantic` (`BaseModel`, `Field`, `model_validate_json`)
* **Config:** `python-dotenv`, `pathlib`, `enum`

## 🏃‍♂️ How to Run
1. Ensure your root `.env` file contains `GEMINI_API_KEY`.
2. Activate your virtual environment and run from the repository root:
```bash
# Install dependencies if needed
python -m pip install pydantic

# Run Day 2 script
python phase_01_first_principles/day_02_structured_output/main.py
```

## 🧪 Verification Tests
* **In-Context Test:** *"What happens if I ask for a refund after 20 days?"* → `is_answer_found: true`, `confidence: "high"`, mentions store credit, and cites `"After 14 days, only store credit is offered."`
* **Missing-Info Test:** *"Do you offer phone support?"* → `is_answer_found: false`, `confidence: "low"`, `citations: []`, and returns the fallback message.