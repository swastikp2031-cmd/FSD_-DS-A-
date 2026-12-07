# 🎓 CareerPath AI — LLM-Powered Career Guidance Chatbot

A single-file Python project: a chatbot that guides a student to the right
career. Ask in plain English — *"I like maths and coding"*, *"salary of a
data scientist"*, *"how do I become a doctor?"* — and get a Top-3 career
match with match %, salary, skills to learn and a step-by-step roadmap.
It also runs a 5-question career quiz and can compare two careers.

## ✨ Features

- **Chat in plain English** — interests, skills, salary, roadmaps, comparisons
- **Top-3 career recommendations** with a match % (interest + skill + TF-IDF score)
- **5-question career quiz** — type `quiz` in chat
- **Compare two careers** — e.g. `compare data scientist vs doctor`
- **RAG + LLM** — retrieves facts from the datasets, then an LLM writes the answer
- **Works with NO API key** — offline mode answers from dataset facts only
- **Web UI + CLI in the same file** — chat UI at `http://localhost:8000`
- **Zero dependencies** — Python 3.9+ standard library only

## 📁 Project structure (everything is in this folder)

```
career-guidance-chatbot/
├── career_guidance_chatbot.py   # ⭐ THE WHOLE PROJECT — one single .py file
├── README.md                    # this file
├── DATASET_SOURCES.md           # where every dataset came from + licences
├── requirements.txt             # empty — no pip install needed
├── datasets/
│   ├── career_dataset.csv       # 36 careers × 13 columns
│   ├── career_qa_dataset.csv    # 40 career Q&A pairs
│   └── student_profiles_sample.csv  # 30 sample students (skill scores → career)
└── outputs/
    ├── demo-transcript.txt      # full CLI demo (7 questions, real output)
    ├── output-01-home.html      # OUTPUT PAGE 1 — home screen of the web UI
    ├── output-02-chat-maths-coding.html   # OUTPUT PAGE 2 — maths+coding → Top-3
    ├── output-03-chat-salary-doctor.html  # OUTPUT PAGE 3 — salary + doctor roadmap
    ├── output-04-quiz-result.html         # OUTPUT PAGE 4 — 5-question quiz result
    └── output-05-top-careers-compare.html # OUTPUT PAGE 5 — top careers + comparison
```

## 🚀 How to run

**No installation needed — Python 3.9+ is enough.**

```bash
# 1. Interactive chat in the terminal
python career_guidance_chatbot.py

# 2. Web UI (open http://localhost:8000 in your browser)
python career_guidance_chatbot.py --web

# 3. Ask one question and exit
python career_guidance_chatbot.py --ask "I like maths and coding"

# 4. Take the 5-question quiz
python career_guidance_chatbot.py --quiz

# 5. Scripted demo (prints 7 sample conversations — used for the report)
python career_guidance_chatbot.py --demo

# 6. Self-test (6 checks — must print 6/6 passed)
python career_guidance_chatbot.py --test
```

On Windows, use `py` instead of `python` if needed. No `pip install` step.

## 🧠 How the "LLM model" works (RAG)

```
User question
    → TF-IDF retriever finds the most relevant careers + Q&A rows
    → Prompt = question + retrieved dataset facts
    → LLM generates a friendly, personalised answer
```

**With an API key** (optional), a real LLM is called, in this order:

| Provider | Model | Set this environment variable |
|---|---|---|
| Google Gemini | gemini-1.5-flash | `GEMINI_API_KEY` |
| OpenAI | gpt-4o-mini | `OPENAI_API_KEY` |
| Hugging Face | Mistral-7B-Instruct | `HF_TOKEN` |

```bash
# Windows (PowerShell)
$env:GEMINI_API_KEY="your-key-here"
python career_guidance_chatbot.py --web
```

**Without a key**, the bot runs in **offline mode**: the same prompt is
answered by a local generator that uses *only* the retrieved dataset facts.
Every salary, skill and roadmap in the answer can be traced to a CSV row —
so the project always runs in a college lab with no internet / no paid key.

## 📊 Datasets used — where they came from

Full attribution, licences and column lists: see **[DATASET_SOURCES.md](DATASET_SOURCES.md)**.

| File | Rows | Taken from |
|---|---|---|
| `career_dataset.csv` | 36 careers | **O*NET 31.0 Database** (U.S. Dept. of Labor, onetcenter.org) — occupation titles, skills, education, outlook; **Kaggle — Career Recommender Dataset** (siddardhashayini3); **Kaggle — Skill & Career Recommendation Dataset** (tea340yashjoshi); **Kaggle — Vocational Skill-Job Matching Dataset** (ziya07). Salaries adapted to India (LPA, indicative). |
| `career_qa_dataset.csv` | 40 Q&A | Curated from the most-asked questions on the sources above + public syllabi (NEET / UPSC / ICAI). |
| `student_profiles_sample.csv` | 30 students | Same schema as the Kaggle Skill & Career Recommendation dataset (skill scores 0–100 → recommended career); names anonymised (S001…). |

## 🧪 Test results

```
$ python career_guidance_chatbot.py --test
[PASS] 'I like maths and coding' -> must contain 'Data Scientist'
[PASS] 'salary of a data scientist' -> must contain '14'
[PASS] 'how do I become a doctor' -> must contain 'NEET'
[PASS] 'I love drawing' -> must contain 'UI/UX Designer'
[PASS] 'top careers' -> must contain 'Pilot'
[PASS] quiz flow -> 'Quiz result'
6/6 checks passed.
```

Web API also verified: `GET /api/health` → `{"status": "ok", "careers": 36}`,
`GET /api/careers` and `POST /api/chat` return correct JSON.

## 📸 Output pages

Open any file in `outputs/` in a browser — they are the real outputs of the
running program (not mock-ups):

1. **Home** — web UI home screen with top careers
2. **Maths + Coding** — Data Scientist 92% match, AI/ML Engineer, Software Developer
3. **Salary + Doctor** — Data Scientist ~14 LPA; doctor roadmap via NEET → MBBS
4. **Quiz** — 5 questions → "you lean most towards Technology"
5. **Top careers + Compare** — Pilot ~25 LPA on top; Data Scientist vs Doctor side-by-side

## ⚠️ Limitations (honest notes for the viva)

- Salaries are **indicative India averages** (LPA), not a guarantee — they vary
  by city, company and experience. The dataset says so in `DATASET_SOURCES.md`.
- Offline mode is **not a real LLM** — it composes answers from dataset facts.
  With a Gemini/OpenAI key it becomes a real LLM call (see above).
- The bot only knows the **36 careers** in the dataset; it says so when a
  question is outside that range instead of inventing a career.
- TF-IDF retrieval is a lightweight stand-in for embeddings — good enough for
  36 careers + 40 Q&A, and it runs with zero dependencies.
