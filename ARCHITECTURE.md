# Bioenergetics RAG — Document Q&A System

**Practice Project — eVantage Data Science V1.0, Lesson 6 (Generative AI & RAG Systems)**

Sistem RAG (Retrieval-Augmented Generation) pentru Q&A pe un corpus de biochimie/endocrinologie centrat pe câmpul semantic Ray Peat: steroidogeneză, tiroidă/metabolism, stres/ritm circadian, bioenergetică/CO2, gut health/PUFA.

---

## 1. Obiectiv

Construirea unui pipeline RAG complet — de la scraping până la Q&A conversațional — care demonstrează înțelegere pe:
- chunking și trade-off-urile lui
- embeddings și similaritate vectorială
- retrieval top-k
- riscurile de hallucination ale unui LLM atunci când contextul recuperat e insuficient sau nu acoperă premisa întrebării

Un unghi specific al proiectului: corpusul (Wikipedia, biochimie mainstream) **nu conține framing-ul Ray Peat** pe subiectele respective — doar consensul standard. Această discrepanță e folosită intenționat ca sursă de failure cases și exemple de hallucination, nu evitată.

---

## 2. Corpus

~20 pagini Wikipedia, grupate pe 5 clustere semantice suprapuse (intenționat, pentru a testa capacitatea retrieval-ului de a discerne):

| Cluster | Pagini |
|---|---|
| Steroidogeneză | Testosterone, Androsterone, Dihydrotestosterone, Pregnenolone, Progesterone, Steroidogenesis |
| Tiroidă / metabolism | Triiodothyronine, Thyroid_hormones, Hypothyroidism, Basal_metabolic_rate, Cellular_respiration, Glycolysis |
| Stres / circadian | Cortisol, Circadian_rhythm, Hypothalamic–pituitary–adrenal_axis |
| Bioenergetică / CO2 | Bioenergetics, Hypercapnia, Bohr_effect |
| Gut / inflamație / grăsimi | Lipopolysaccharide, Gut_flora, Polyunsaturated_fat |

---

## 3. Arhitectura sistemului

```mermaid
flowchart TD
    A[Wikipedia API] -->|scrape.py| B[Raw text .txt]
    B -->|chunking.py| C[Chunks .jsonl]
    C -->|embeddings.py - Gemini text-embedding-004| D[Vectori dense]
    D -->|vector_store.py| E[(Qdrant local
    file-based)]

    F[User query] --> G[Next.js chat UI]
    G -->|POST /query| G2[FastAPI backend]
    G2 -->|embed query| H[Gemini text-embedding-004]
    H -->|cosine similarity search top-k| E
    E -->|chunk-uri recuperate top-N + scoruri| L{Reranker}
    L -->|Gemini-as-reranker
    prompt-based scoring| I[Prompt construction]
    L -->|Cross-encoder local
    ms-marco-MiniLM| I
    I -->|top-k final + context + query| J[Gemini 2.5 Flash - generare]
    J -->|stream raspuns| G2
    G2 -->|SSE / streaming| G

    K[notebooks/] -.->|chunk size sweep,
    similarity explanation,
    failure case analysis,
    recall@k / precision@k / MRR
    comparate pe cele 3 configuratii| E
```

**Flux logic pe scurt:**
1. **Ingestion** (o singură dată, offline): scraping → chunking → embeddings → index Qdrant
2. **Query time** (la fiecare întrebare din chat): query → embedding → dense search top-k în Qdrant → construire prompt cu context → generare răspuns → afișare în UI

---

## 4. Stack tehnic

| Componentă | Alegere | Motivație |
|---|---|---|
| Scraping | Wikipedia API (`action=query&prop=extracts`) | text curat, fără a parsa HTML/wiki-markup |
| Chunking | Sentence-based grouping, configurabil (size/overlap) | evită tăierea propozițiilor la mijloc |
| Embeddings | Gemini `gemini-embedding-001`, 768 dim (MRL-truncat din 3072, renormalizat) | folosește creditul Google API existent ($10), fără nevoie de model local greu. Vezi §9 pentru de ce nu `text-embedding-004` |
| Vector store | Qdrant, mod local (fișier pe disk) | fără Docker, mai simplu de rulat decât instanța de la job |
| Generare | Gemini `3.6 Flash` | rapid, ieftin. `2.5 Flash` nu mai e disponibil pe chei noi — vezi §9 |
| Retrieval | Dense (cosine similarity), top-N=20 înainte de rerank | recuperare rapidă a candidaților |
| Reranking | **Dual — comparate una vs alta**: (a) Gemini-as-reranker (prompt care scorează fiecare chunk vs query), (b) cross-encoder local (`ms-marco-MiniLM-L-6-v2` via sentence-transformers) | permite comparație empirică pe recall@k/MRR — motivul central al notebook-ului de metrici |
| Frontend | **Next.js 16 (App Router) + TypeScript + Tailwind v4 + shadcn/ui**, streaming răspuns (SSE) | stack web modern, standard pentru portofolii — arată bine pe GitHub/LinkedIn, componente de chat gata stilizate (shadcn), streaming pentru UX de tip "typing". Specul cerea 14; vezi §9 |
| Backend API | FastAPI (Python), servește pipeline-ul RAG ca endpoint REST | separă clar logica RAG de frontend; Next.js consumă `/query` ca API |

**Buget estimat:** ~20 pagini × embeddings + câteva zeci de query-uri de test + generare pe Flash → cu mult sub $10 credit.

---

## 5. Structura proiectului

```
rag_bioenergetics/
├── README.md
├── ARCHITECTURE.md          (acest document)
├── backend/
│   ├── requirements.txt
│   ├── config.py             # subiecte, chunk size, model names, path-uri
│   ├── scrape.py             # Pas 1: WebScraping
│   ├── chunking.py            # Pas 2: Text chunking
│   ├── embeddings.py          # Pas 3: Gemini embeddings (query + batch)
│   ├── vector_store.py        # Pas 4: Qdrant local — upsert + search
│   ├── reranker.py             # Reranking: Gemini-as-reranker + cross-encoder local
│   ├── pipeline.py             # Pas 5: retrieval + rerank + prompt building + generare
│   ├── api.py                  # FastAPI — endpoint /query (streaming)
│   └── data/
│       ├── raw/                # .txt per pagină Wikipedia
│       ├── chunks.jsonl
│       └── qdrant_local/       # index Qdrant persistat pe disk
├── frontend/
│   ├── app/                    # Next.js App Router
│   ├── components/             # shadcn/ui + chat components
│   └── package.json
└── notebooks/
    ├── 01_chunking_experiments.ipynb
    └── 02_similarity_metrics_and_failure_cases.ipynb
```

---

## 6. Mapare pe cerințele eVantage

| Cerință eVantage | Unde e acoperită |
|---|---|
| WebScraping | `scrape.py` |
| Text chunking | `chunking.py` |
| Generate embeddings | `embeddings.py` |
| Retrieve top-k relevant chunks | `pipeline.py` + `vector_store.py` |
| Generate response | `pipeline.py` (Gemini Flash) + `api.py` (SSE) + `frontend/` (UI) |
| **Similarity score explanation** | `notebooks/02_similarity_metrics_and_failure_cases.ipynb` |
| **Chunk size experimentation** | `notebooks/01_chunking_experiments.ipynb` |
| **Failure case analysis** | `notebooks/02_similarity_metrics_and_failure_cases.ipynb` (query-uri ambigue între clustere înrudite, ex. pregnenolon → progesteron vs DHT) |
| **Hallucination example** | documentat direct în frontend/README, cu query specific unde sursele Wikipedia nu au framing Ray Peat, iar modelul completează cu informație nesusținută de context |
| **Metrici de retrieval (recall@k, precision@k, MRR)** | `notebooks/02_similarity_metrics_and_failure_cases.ipynb`, pe un golden set de query→chunk-uri relevante adnotate manual, comparate pe dense-only vs Gemini-rerank vs cross-encoder-rerank |

---

## 7. Plan de evaluare (detaliu)

**Notebook 1 — Chunking experiments:**
- rulare pipeline cu 3 valori de `chunk_size` (~180 / ~400 / ~900 caractere)
- aceleași 5-6 query-uri testate pe fiecare variantă
- comparare: ce chunk-uri sunt recuperate, scoruri de similaritate, calitatea răspunsului generat
- concluzii scrise pe trade-off context vs precizie

**Notebook 2 — Similarity, metrici de retrieval + failure cases:**
- explicație cosine similarity pe exemple concrete din corpus
- distribuția scorurilor pe query-urile de test
- **golden set**: ~15-20 query-uri cu chunk-uri relevante adnotate manual (necesar pentru a calcula metrici, nu doar a le raporta)
- **Recall@k, Precision@k, MRR** calculate pe **3 configurații, comparate direct**:
  1. dense-only (baseline)
  2. dense + Gemini-as-reranker
  3. dense + cross-encoder local
- interpretare: unde câștigă rerankingul (query-uri ambigue între hormoni înrudiți) și unde nu aduce diferență (query-uri deja clare pentru dense retrieval) — plus diferența de latență între cele două metode de reranking
- 2-3 failure cases documentate (query ambiguu care traversează clustere, ex. "ce leagă cortizolul de conversia T4→T3") — testate pe toate cele 3 configurații, ca să arate dacă rerankingul chiar rezolvă failure case-ul sau doar mută problema

**Hallucination example (în app/README):**
- query specific unde Wikipedia (mainstream) nu susține o legătură pe care Ray Peat o face explicit (ex. framing pe PUFA/endotoxine) — se documentează dacă/cum modelul "completează" din cunoștințe generale, nesusținute de context

---

## 8. Împărțirea muncii

| Componentă | Proprietar |
|---|---|
| Logica RAG (chunking, embeddings, retrieval, prompt de generare) | implementat de Claude |
| Frontend (Next.js + Tailwind + shadcn/ui) | implementat de Claude |
| Backend API (FastAPI) | implementat de Claude |
| Notebooks de evaluare | implementate de Claude, interpretare/concluzii revizuite de EDN |

---

## 9. Devieri față de specificația inițială

Fiecare abatere de mai jos a apărut la implementare, nu din preferință.

| Spec cerea | S-a folosit | De ce |
|---|---|---|
| `text-embedding-004` | `gemini-embedding-001` (768 dim) | 004 e în retragere; 001 e succesorul suportat. 768 în loc de 3072 ține cache-ul mic — truncarea MRL cere renormalizare manuală, făcută în `embeddings.py` |
| `gemini-2.5-flash` | `gemini-3.6-flash` | API-ul răspunde `404 … no longer available to new users` pentru 2.5 Flash pe chei noi. Verificat prin `models.list()` |
| `thinking_budget=0` la reranker | `thinking_level="minimal"` | Gemini 3.x nu acceptă `thinking_budget`; răspunde `400 INVALID_ARGUMENT` |
| Next.js 14 | Next.js 16 | `create-next-app@latest` instalează 16, iar shadcn/ui actual e construit pe Base UI + Tailwind v4 și presupune stack-ul curent. App Router-ul e același. Consecință: Base UI folosește `render={...}`, nu `asChild` |
| Gemini-reranker "prompt care primește query + chunk" | un singur apel care scorează toate cele 20 de pasaje, cu `response_schema` | aceeași ordonare, de ~20 de ori mai ieftin și mai rapid. Marcat `ponytail:` în `reranker.py` |
| ~20 pagini | 21 pagini | numărătoarea exactă a listei din spec |
| golden set adnotat manual | adnotare asistată prin (pagini permise × grupuri de termeni în ȘI), apoi revizuită | 2557 de chunk-uri nu se adnotează manual. Un singur keyword s-a dovedit prea larg (66 de chunk-uri "relevante" pentru o întrebare), deci condițiile sunt conjunctive și notebook-ul are un `assert` care respinge orice regulă cu 0 sau >20 de potriviri |

Nemodificat față de spec: Wikipedia API cu `prop=extracts`, chunking pe propoziții,
Qdrant local file-based fără Docker, dense top-20 → rerank → top-k, ambele metode
de reranking implementate și comparate, FastAPI cu SSE, structura de fișiere.

### Limitări cunoscute

- **Un singur proces per index.** Qdrant file-based ia lock exclusiv pe director.
  API-ul și notebook-ul 02 nu pot rula simultan pe același index.
- **Fără memorie conversațională.** Fiecare întrebare e independentă; UI-ul
  păstrează istoricul doar pentru afișare. Un follow-up de tipul "și de ce?" nu
  are contextul întrebării anterioare.
- **Reranking pointwise.** Ambele metode scorează fiecare pasaj izolat, deci
  niciuna nu protejează diversitatea rezultatelor — vezi failure case-ul
  cross-cluster din notebook 02.
- **Golden set de 20 de query-uri.** Suficient pentru direcție, nu pentru
  semnificație statistică.
