# Self-Reflective-Rag

> A reliability-focused RAG pipeline that retrieves company knowledge, evaluates document relevance, verifies answer grounding, revises unsupported responses, and improves failed searches through query rewriting.

## Project Overview

Traditional RAG systems usually follow a simple process:

```text
Retrieve → Generate
```

However, retrieved documents may be irrelevant, and a generated answer may be unsupported or fail to address the question.

This project adds multiple self-correction stages:

```text
Route → Retrieve → Filter → Generate → Verify → Revise → Evaluate → Retry
```

The result is a more reliable workflow that can:

* Decide when retrieval is necessary
* Filter irrelevant document chunks
* Detect unsupported claims
* Revise an answer using retrieved evidence
* Evaluate whether the answer is actually useful
* Rewrite weak search queries and retrieve again
* Return a safe fallback instead of hallucinating

## Architecture

```text
START
  |
  v
Decide Retrieval
  |
  |-- General Question --> Direct Generation --> END
  |
  |-- Company Question --> FAISS Retrieval
                                  |
                                  v
                         Relevance Grading
                           |
                           |-- No relevant documents
                           |          |
                           |          v
                           |   "No answer found" --> END
                           |
                           v
                       RAG Generation
                           |
                           v
                  Grounding Check (IsSUP)
                           |
                           |-- Unsupported
                           |       |
                           |       v
                           |   Revise Answer
                           |       |
                           |       v
                           |   Check Again
                           |
                           v
                  Usefulness Check (IsUSE)
                           |
                           |-- Useful --> END
                           |
                           |-- Not useful
                                  |
                                  v
                           Rewrite Query
                                  |
                                  v
                           Retrieve Again
```

## Key Engineering Features

### Intelligent Retrieval Routing

The system first decides whether external company knowledge is required.

* General questions are answered directly.
* Company-specific questions are routed through the RAG pipeline.
* Uncertain questions default to retrieval for greater reliability.

This avoids unnecessary vector searches and reduces latency and API usage.

### Semantic Search with FAISS

Company PDFs are:

1. Loaded with `PyPDFLoader`
2. Divided into overlapping chunks
3. Converted into OpenAI embeddings
4. Indexed in a FAISS vector store
5. Retrieved through semantic similarity search

```python
retriever = vector_store.as_retriever(
    search_kwargs={"k": 4}
)
```

### LLM-Based Relevance Grading

Semantic similarity does not guarantee that a retrieved chunk can help answer the question.

Each retrieved document is independently evaluated, and only topic-relevant chunks are passed to the answer generator.

```python
if decision.is_relevant:
    relevant_docs.append(document)
```

This prevents unrelated content from entering the generation context.

### Grounding Verification with IsSUP

`IsSUP` checks whether every meaningful claim in the generated answer is supported by the retrieved context.

Possible results:

```text
fully_supported
partially_supported
no_support
```

The verifier also extracts supporting evidence, making the result easier to inspect and debug.

### Self-Correction Loop

If an answer contains unsupported content, the system revises it using only the retrieved context.

```text
Generate → IsSUP → Revise → IsSUP
```

A retry limit prevents:

* Infinite graph loops
* Excessive API calls
* Uncontrolled latency
* Unnecessary cost

### Usefulness Evaluation with IsUSE

A grounded answer is not always a useful answer.

`IsUSE` checks whether the response directly addresses the original question.

```text
IsSUP: Is the answer supported by the documents?
IsUSE: Does the answer actually answer the question?
```

This separation allows the system to detect answers that are factually correct but incomplete, generic, or off-topic.

### Query Rewriting and Retrieval Retry

When an answer is supported but not useful, the system does not immediately fail.

Instead, it rewrites the retrieval query with document-friendly keywords and performs another search.

```text
Not useful → Rewrite query → Retrieve again
```

The original user question remains unchanged. Only the internal retrieval query is optimized.

### Safe Fallback

If the system cannot find a reliable and useful answer after the allowed retries, it returns:

```text
No answer found.
```

This is safer than allowing the model to create unsupported company information.

## Technology Stack

| Technology       | Purpose                                           |
| ---------------- | ------------------------------------------------- |
| Python           | Core application logic                            |
| LangGraph        | Stateful workflow and conditional routing         |
| LangChain        | Document, prompt, and model integration           |
| OpenAI           | Generation, embeddings, and structured evaluation |
| FAISS            | Vector storage and semantic retrieval             |
| Pydantic         | Structured LLM outputs                            |
| PyPDF            | PDF document loading                              |
| Jupyter Notebook | Development and experimentation                   |

## Graph State

LangGraph uses a shared state to pass information between nodes.

```python
class State(TypedDict):
    question: str
    retrieval_query: str
    rewrite_tries: int
    need_retrieval: bool
    docs: List[Document]
    relevant_docs: List[Document]
    context: str
    answer: str
    issup: str
    retries: int
    isuse: str
    use_reason: str
```

The state tracks:

* The original question
* The internal retrieval query
* Retrieved and relevant documents
* Generated context and answer
* Grounding and usefulness results
* Revision and query-rewrite attempts

## Project Structure

```text
self-corrective-rag-langgraph/
│
├── self_rag_step7.ipynb
├── documents/
│   ├── Company_Policies.pdf
│   ├── Company_Profile.pdf
│   └── Product_and_Pricing.pdf
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/samiagitt/self-corrective-rag-langgraph.git
cd self-corrective-rag-langgraph
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```text
langchain
langchain-community
langchain-openai
langchain-text-splitters
langgraph
faiss-cpu
pypdf
pydantic
python-dotenv
jupyter
```

### 4. Configure the API key

Create a `.env` file:

```env
OPENAI_API_KEY=your_openai_api_key
```

Make sure `.env` is included in `.gitignore`.

```text
.env
venv/
__pycache__/
.ipynb_checkpoints/
```

### 5. Add source documents

Place the company PDFs inside the `documents` directory. If you use different filenames, update the corresponding paths in the notebook.

### 6. Run the project

```bash
jupyter notebook
```

Open `self_rag_step7.ipynb` and run the cells in order.

## Example Input

```python
initial_state = {
    "question": "Describe NexaAI's company culture.",
    "retrieval_query": "",
    "rewrite_tries": 0,
    "need_retrieval": False,
    "docs": [],
    "relevant_docs": [],
    "context": "",
    "answer": "",
    "issup": "",
    "retries": 0,
    "isuse": "not_useful",
    "use_reason": ""
}

result = app.invoke(
    initial_state,
    config={"recursion_limit": 80}
)

print(result["answer"])
```

## Design Decisions and Trade-Offs

### Why use overlapping chunks?

Chunk overlap helps preserve information that may be divided across chunk boundaries. However, excessive overlap increases index size and may retrieve duplicate information.

### Why use an LLM relevance grader?

Vector retrieval is fast, but similarity alone may return loosely related content. An LLM grader improves precision, although it introduces additional latency and API cost.

### Why separate grounding from usefulness?

Combining both checks into one evaluator makes failures harder to understand. Separate graders make the workflow more observable:

* A grounding failure triggers answer revision.
* A usefulness failure triggers query rewriting.

### Why use bounded retries?

Self-correction loops need clear stopping conditions. This project limits answer revisions and query rewrites to maintain predictable cost and execution time.

## Production Improvements

The next production-focused improvements would include:

* Source citations with document names and page numbers
* Cross-encoder reranking
* Metadata-based retrieval filters
* Automated evaluation with RAGAS or custom datasets
* LangSmith tracing and monitoring
* Response caching
* Token and cost tracking
* Async or parallel relevance grading
* Error handling and structured logging
* FastAPI service layer
* Human review for sensitive use cases
* Authentication and document-level access control

## Skills Demonstrated

This project demonstrates practical understanding of:

* Retrieval-Augmented Generation
* Agentic and graph-based AI workflows
* Semantic search and vector databases
* Prompt engineering
* Structured LLM outputs
* Conditional routing
* Stateful workflows
* Hallucination reduction
* Answer grounding
* Query transformation
* Retry and fallback strategies
* Reliability, latency, and cost trade-offs

## Author

**Samia Tabassum**

Computer Science student focused on AI engineering, RAG systems, and agentic AI.

GitHub: [samiagitt](https://github.com/samiagitt)
