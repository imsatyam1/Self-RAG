# Self-RAG: Self-Reflective Retrieval-Augmented Generation

A hands-on, notebook-driven implementation of **Self-RAG** — a framework that teaches a
Large Language Model to *retrieve on demand* and *critique its own output* instead of
blindly stuffing retrieved documents into the prompt.

This repository walks through the technique step by step across seven notebooks
(`self_rag_step1.ipynb` … `self_rag_step7.ipynb`), building from a naive RAG baseline up
to a fully self-reflective pipeline with reflection tokens, retrieval grading, and
answer verification.

---

## Table of Contents

- [What is Self-RAG?](#what-is-self-rag)
- [Why Self-RAG? (Problem with Naive RAG)](#why-self-rag-problem-with-naive-rag)
- [The Four Reflection Tokens](#the-four-reflection-tokens)
- [Architecture](#architecture)
  - [High-Level Pipeline](#high-level-pipeline)
  - [Detailed Flow](#detailed-flow)
  - [Component Breakdown](#component-breakdown)
- [Repository Structure](#repository-structure)
- [Notebook Walkthrough](#notebook-walkthrough)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Key Concepts](#key-concepts)
- [Results & Benefits](#results--benefits)
- [Limitations](#limitations)
- [References](#references)

---

## What is Self-RAG?

**Self-RAG** (Self-Reflective Retrieval-Augmented Generation) is a framework introduced by
Asai et al. (2023) that trains an LLM to:

1. **Decide whether retrieval is even needed** for a given query.
2. **Retrieve passages** only when useful.
3. **Critique each retrieved passage** for relevance.
4. **Generate an answer** grounded in the passages it judged relevant.
5. **Critique its own answer** for factual support and overall usefulness.

Unlike standard RAG — which always retrieves a fixed number of chunks and always answers —
Self-RAG makes retrieval and generation **adaptive and self-evaluated** using special
*reflection tokens*.

> **Paper:** *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*
> — Akari Asai, Zeqiu Wu, Yizhong Wang, Avirup Sil, Hannaneh Hajishirzi (ICLR 2024, Oral)
> **arXiv:** https://arxiv.org/abs/2310.11511
> **OpenReview:** https://openreview.net/forum?id=hSyW5go0v8
> **Official code:** https://github.com/AkariAsai/self-rag

---

## Why Self-RAG? (Problem with Naive RAG)

Standard ("naive") RAG has three well-known failure modes:

| Failure Mode | Description |
| --- | --- |
| **Unnecessary retrieval** | Retrieves documents even when the model already knows the answer, wasting latency and risking noise. |
| **Irrelevant context** | Retrieved chunks may be off-topic, and the model still uses them, producing hallucinated or diluted answers. |
| **Unverified answers** | The model never checks whether its answer is actually supported by the retrieved evidence. |

Self-RAG addresses all three by making the model **reflect** at every stage.

---

## The Four Reflection Tokens

Self-RAG introduces four special tokens that the model learns to emit. They act as
control signals and self-critiques.

| Token | Name | Values | Purpose |
| --- | --- | --- | --- |
| `[Retrieve]` | Retrieve | `yes` / `no` / `continue` | Should we retrieve at all? Is another retrieval round needed? |
| `[IsRel]` | Is Relevant | `relevant` / `irrelevant` | Is the retrieved passage relevant to the query? |
| `[IsSup]` | Is Supported | `fully supported` / `partially supported` / `no support` | Is the generated statement grounded in the passage? |
| `[IsUse]` | Is Useful | `5` … `1` | Overall usefulness of the final response. |

These tokens are generated **inline** with the text, so the model interleaves
retrieval decisions, critiques, and generation in a single autoregressive stream.

---

## Architecture

### High-Level Pipeline

```mermaid
flowchart TD
    Q[User Query] --> R{"[Retrieve]<br/>Do we need retrieval?"}
    R -- "no" --> G1[Generate directly<br/>from parametric knowledge]
    R -- "yes" --> RET[Retriever<br/>vector / BM25 / hybrid]
    RET --> DOCS[Top-k Passages]
    DOCS --> REL{"[IsRel]<br/>Passage relevant?"}
    REL -- "irrelevant" --> DROP[Discard passage]
    DROP --> REL
    REL -- "relevant" --> GEN[Generate segment<br/>grounded in passage]
    GEN --> SUP{"[IsSup]<br/>Statement supported?"}
    SUP -- "no support" --> REGEN[Regenerate /<br/>retrieve more]
    REGEN --> RET
    SUP -- "supported" --> MORE{"[Retrieve]<br/>continue?"}
    MORE -- "continue" --> RET
    MORE -- "no" --> USE{"[IsUse]<br/>Score usefulness"}
    USE --> FINAL[Final Answer]
    G1 --> USE
```

### Detailed Flow

```mermaid
sequenceDiagram
    participant U as User
    participant M as LLM (Self-RAG)
    participant R as Retriever
    participant V as Vector Store

    U->>M: Query
    M->>M: Emit [Retrieve]=yes/no
    alt Retrieval needed
        M->>R: Retrieve(query)
        R->>V: Similarity search (top-k)
        V-->>R: Candidate passages
        R-->>M: Passages
        loop For each passage
            M->>M: Emit [IsRel] relevant/irrelevant
            alt Relevant
                M->>M: Generate grounded segment
                M->>M: Emit [IsSup] supported?
            else Irrelevant
                M->>M: Skip passage
            end
        end
        M->>M: Emit [Retrieve]=continue/no
    end
    M->>M: Emit [IsUse] 1-5
    M-->>U: Final answer + critique trace
```

### Component Breakdown

| Component | Role | Typical Implementation |
| --- | --- | --- |
| **Retriever** | Fetches candidate passages | FAISS / Chroma vector store, BM25, or hybrid |
| **Embedder** | Encodes queries & documents | `sentence-transformers`, OpenAI embeddings |
| **Generator (Critic LM)** | Emits reflection tokens + text | Fine-tuned or prompted LLM (GPT, Llama, Mistral) |
| **Reflection Controller** | Parses tokens, routes control flow | Python orchestration layer |
| **Segment Scorer** | Aggregates `[IsSup]` / `[IsUse]` scores | Weighted ranking of candidate outputs |
| **Document Store** | Source corpus | `documents/` folder (PDF, TXT, HTML) |

---

## Repository Structure

```
Self RAG/
├── README.md                 # This file
├── requirments.txt           # Python dependencies
├── documents/                # Source corpus for retrieval
├── self_rag_step1.ipynb      # Baseline naive RAG
├── self_rag_step2.ipynb      # Document loading & chunking
├── self_rag_step3.ipynb      # Embeddings & vector store
├── self_rag_step4.ipynb      # Retrieval + generation
├── self_rag_step5.ipynb      # Relevance critique ([IsRel])
├── self_rag_step6.ipynb      # Support critique ([IsSup])
├── self_rag_step7.ipynb      # Full Self-RAG loop + [IsUse]
```

---

## Notebook Walkthrough

| Step | Notebook | What You Build |
| --- | --- | --- |
| 1 | `self_rag_step1.ipynb` | Naive RAG baseline — always retrieve, always answer. Establishes the failure modes. |
| 2 | `self_rag_step2.ipynb` | Load documents from `documents/`, split into overlapping chunks. |
| 3 | `self_rag_step3.ipynb` | Embed chunks and index them in a vector store. |
| 4 | `self_rag_step4.ipynb` | Retrieve top-k and generate an answer with an LLM. |
| 5 | `self_rag_step5.ipynb` | Add the `[IsRel]` relevance critique to filter passages. |
| 6 | `self_rag_step6.ipynb` | Add the `[IsSup]` support critique to verify groundedness. |
| 7 | `self_rag_step7.ipynb` | Assemble the full loop: `[Retrieve]` → `[IsRel]` → `[IsSup]` → `[IsUse]`. |

---

## Installation

```bash
# 1. Clone / open the project
cd "D:\Self RAG"

# 2. Create a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

# 3. Install dependencies
pip install -r requirments.txt

# 4. Register the Jupyter kernel
python -m ipykernel install --user --name self-rag
```

---

## Configuration

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
# Optional: local / alternative providers
# HUGGINGFACEHUB_API_TOKEN=hf_...
# OLLAMA_BASE_URL=http://localhost:11434
```

Place your source documents (PDF, TXT, MD, HTML) in the `documents/` folder before
running the ingestion notebooks.

---

## Usage

```bash
jupyter notebook
```

Then open the notebooks in order (`self_rag_step1.ipynb` → `self_rag_step7.ipynb`).
Each notebook is self-contained and builds on the previous one.

Minimal programmatic example of the final loop:

```python
from self_rag import SelfRAG

rag = SelfRAG(documents_dir="documents", model="gpt-4o-mini", top_k=5)
result = rag.query("What is self-reflective retrieval-augmented generation?")

print(result.answer)
print(result.trace)   # [Retrieve], [IsRel], [IsSup], [IsUse] decisions
```

---

## Key Concepts

- **Adaptive retrieval** — retrieval is conditional, not mandatory.
- **Reflection tokens** — learned control/critique signals emitted inline with text.
- **Segment-level grounding** — each generated segment is checked against its source passage.
- **Self-critique** — the model scores its own output for support and usefulness.
- **Inference-time control** — token probabilities can be weighted to trade off
  factuality vs. fluency without retraining.

---

## Results & Benefits

- **Higher factuality** on long-form QA (e.g., PopQA, PubHealth, ASQA) versus standard RAG.
- **Fewer hallucinations** thanks to `[IsSup]` verification.
- **Lower latency** on queries that don't need retrieval (`[Retrieve]=no`).
- **Better citation accuracy** because only relevant passages are used.

---

## Limitations

- Requires a model capable of emitting and respecting reflection tokens (fine-tuning or
  careful prompting).
- Multiple critique passes increase token cost and latency when retrieval *is* needed.
- Quality depends heavily on the retriever and chunking strategy.
- Reflection-token parsing adds orchestration complexity.

---

## References

1. **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection**
   Asai, Wu, Wang, Sil, Hajishirzi — ICLR 2024 (Oral).
   - arXiv: https://arxiv.org/abs/2310.11511
   - OpenReview: https://openreview.net/forum?id=hSyW5go0v8
   - Official code: https://github.com/AkariAsai/self-rag

2. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks**
   Lewis et al., 2020 — https://arxiv.org/abs/2005.11401

3. **Lost in the Middle: How Language Models Use Long Contexts**
   Liu et al., 2023 — https://arxiv.org/abs/2307.03172

---

## License

This project is for educational purposes. The Self-RAG method and original code are the
work of the paper's authors; refer to their repository for licensing of the reference
implementation.
