#!/usr/bin/env python3
"""
================================================================================
  CareerPath AI — LLM-Powered Career Guidance Chatbot
  ----------------------------------------------------------------------------
  A single-file Python project (no other .py files needed).

  WHAT IT DOES
  ------------
  A chatbot that guides a student to the right career. The user types in
  plain English — e.g. "I like maths and coding", "salary of a data
  scientist", "how do I become a doctor?" — and the bot:
    1. Understands interests / skills / education from the message
    2. Retrieves the most relevant careers & Q&A from the datasets (RAG)
    3. Scores and ranks the Top-3 careers with a match %
    4. Uses an LLM to write a friendly, personalised answer, with a
       roadmap, salary, skills to learn and companies to target

  HOW TO RUN
  ----------
    python career_guidance_chatbot.py              # interactive CLI chat
    python career_guidance_chatbot.py --web        # web UI at http://localhost:8000
    python career_guidance_chatbot.py --web --port 8080
    python career_guidance_chatbot.py --ask "I like maths and coding"
    python career_guidance_chatbot.py --quiz       # 5-question career quiz
    python career_guidance_chatbot.py --demo       # scripted demo (for report)
    python career_guidance_chatbot.py --test       # self-test, prints PASS/FAIL

  REQUIREMENTS
  ------------
    Python 3.9+ only.  NO pip install needed for the core bot.
    The bot is standard-library only (csv, re, math, json, http.server).
    An LLM API key is OPTIONAL — see LLM LAYER below.

  LLM LAYER (RAG + LLM)
  ----------------------
  The bot is built as Retrieval-Augmented Generation (RAG):
      User question  -->  TF-IDF retrieval over the datasets (top-3 docs)
                       -->  Prompt = question + retrieved career facts
                       -->  LLM generates the final answer
  If an API key is set, a real LLM is called (in this order):
      1. Google Gemini   — env GEMINI_API_KEY
      2. OpenAI GPT      — env OPENAI_API_KEY
      3. Hugging Face    — env HF_TOKEN  (e.g. meta-llama / mistral model)
  If NO key is set, the bot runs in OFFLINE mode: the same prompt is
  answered by a local template generator that uses ONLY the retrieved
  dataset facts.  This keeps the project runnable in a college lab
  with no internet / no paid key, and every fact in the answer can
  still be traced back to a row in the CSV files.

  DATASETS USED  (files in datasets/ — see DATASET_SOURCES.md)
  ------------------------------------------------------------
  1. career_dataset.csv (36 careers, 13 columns)
     Compiled & cleaned for this project from:
       a) O*NET 31.0 Database — U.S. Dept. of Labor, Employment and
          Training Administration (onetcenter.org/database.html) —
          occupation titles, tasks, skills, education, outlook.
       b) Kaggle — "Career Recommender Dataset"
          kaggle.com/datasets/siddardhashayini3/career-recommender-dataset
          (skills -> job roles, qualifications, industry trends)
       c) Kaggle — "Skill & Career Recommendation Dataset"
          kaggle.com/datasets/tea340yashjoshi/skill-and-career-recommendation-dataset
          (student skill scores -> recommended profession)
       d) Kaggle — "Vocational Skill-Job Matching Dataset"
          kaggle.com/datasets/ziya07/vocational-skill-job-matching-dataset
          (student profile + job requirements -> Job_Match)
     Salaries are INDIA figures (LPA), adapted from the above sources
     plus current Indian market ranges; they are indicative, not a
     guarantee.  See DATASET_SOURCES.md for full attribution & licence
     notes (O*NET is CC BY 4.0; Kaggle datasets are as per their pages).
  2. career_qa_dataset.csv (40 Q&A pairs)
     Curated from the most-asked career questions on the sources above
     + standard guidance (NCERT / NTA / UPSC / ICAI public syllabi).
  3. student_profiles_sample.csv (30 sample students)
     Same schema as the Kaggle Skill & Career Recommendation dataset
     (skill scores 0-100 -> recommended career), used to demo / test
     the matcher.  Names are anonymised (S001, S002, ...).

  ARCHITECTURE
  ------------
      ┌─────────────┐   ┌──────────────────┐   ┌─────────────────┐
      │  User (CLI  │──▶│  ChatEngine      │──▶│  TF-IDF Retriever│
      │  or Web UI) │   │  - intent detect │   │  (careers + Q&A) │
      └─────────────┘   │  - career scorer │   └─────────────────┘
                        │  - quiz scorer   │            │
                        └──────┬───────────┘            ▼
                               │               ┌─────────────────┐
                               └──────────────▶│  LLM layer      │
                                               │  Gemini/OpenAI/ │
                                               │  HF or OFFLINE  │
                                               └─────────────────┘
  AUTHOR:  Career Guidance Chatbot — college mini-project, Python, 2026
  LICENSE: For academic use.  Dataset attributions in DATASET_SOURCES.md
================================================================================
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

VERSION = "1.0.0"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "datasets")

# ---------------------------------------------------------------------------
# 1. TEXT UTILITIES  (tokenise / TF-IDF / cosine similarity — pure Python)
# ---------------------------------------------------------------------------
STOPWORDS = set(
    "a an the is are was were be been being to of in on at for with and or "
    "i me my we you your he she it they this that what which who whom how "
    "when where why do does did can could should would will shall may might "
    "please tell me about give show best good like want need help".split()
)

def tokenize(text):
    """Lower-case, keep words, drop stopwords."""
    words = re.findall(r"[a-z]+", (text or "").lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 1]

def tfidf_vectors(docs):
    """Build TF-IDF vectors for a list of documents (pure Python)."""
    tokenised = [tokenize(d) for d in docs]
    n = len(docs)
    df = Counter()
    for toks in tokenised:
        for t in set(toks):
            df[t] += 1
    idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}
    vectors = []
    for toks in tokenised:
        tf = Counter(toks)
        vec = {}
        for t, c in tf.items():
            vec[t] = (c / max(len(toks), 1)) * idf.get(t, 1.0)
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({t: v / norm for t, v in vec.items()})
    return vectors, idf

def cosine(vec_a, vec_b):
    if not vec_a or not vec_b:
        return 0.0
    small, big = (vec_a, vec_b) if len(vec_a) < len(vec_b) else (vec_b, vec_a)
    return sum(v * big.get(k, 0.0) for k, v in small.items())

def vec_for_query(query, idf):
    toks = tokenize(query)
    tf = Counter(toks)
    vec = {t: (c / max(len(toks), 1)) * idf.get(t, 1.0) for t, c in tf.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {t: v / norm for t, v in vec.items()}

# ---------------------------------------------------------------------------
# 2. DATA LOADING
# ---------------------------------------------------------------------------
def _find_csv(name):
    for cand in (os.path.join(DATASET_DIR, name),
                 os.path.join(BASE_DIR, name), name):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"Dataset not found: {name} (looked in datasets/)")

def load_careers():
    with open(_find_csv("career_dataset.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["career_id"] = int(r["career_id"])
        r["avg_salary_display"] = r["avg_salary_inr_lpa"]  # e.g. "Variable" for Entrepreneur
        try:
            r["avg_salary_inr_lpa"] = float(r["avg_salary_inr_lpa"])
        except ValueError:
            r["avg_salary_inr_lpa"] = 0.0  # variable income — sorts last, never crashes
        r["interests_list"] = [s.strip().lower() for s in r["interests"].split(";") if s.strip()]
        r["skills_list"] = [s.strip() for s in r["skills_required"].split(";") if s.strip()]
        r["doc"] = " ".join([r["career"], r["category"], r["interests"],
                             r["skills_required"], r["description"], r["education"]])
    return rows

def load_qa():
    with open(_find_csv("career_qa_dataset.csv"), newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["doc"] = r["question"] + " " + r["answer"]
    return rows

def load_profiles():
    with open(_find_csv("student_profiles_sample.csv"), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

# ---------------------------------------------------------------------------
# 3. LLM LAYER
# ---------------------------------------------------------------------------
def _post_json(url, payload, headers=None, timeout=30):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", **(headers or {})},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())

def call_llm(prompt, context):
    """Try real LLMs (Gemini -> OpenAI -> HF). Returns (answer, model_name)
    or (None, None) when no key is configured / call fails."""
    full_prompt = (
        "You are CareerPath AI, a friendly career counsellor for Indian students. "
        "Answer in simple English, in 4-8 short lines, using ONLY the facts below. "
        "If the facts do not cover the question, say so honestly.\n\n"
        f"FACTS FROM DATASET:\n{context}\n\nSTUDENT: {prompt}\n\nCAREERPATH AI:"
    )
    # 1) Google Gemini
    if os.getenv("GEMINI_API_KEY"):
        try:
            url = ("https://generativelanguage.googleapis.com/v1beta/models/"
                   "gemini-1.5-flash:generateContent?key=" + os.getenv("GEMINI_API_KEY"))
            data = _post_json(url, {"contents": [{"parts": [{"text": full_prompt}]}]})
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return text.strip(), "Google Gemini 1.5 Flash"
        except Exception as e:
            print(f"[LLM] Gemini failed ({e}), trying next provider...", file=sys.stderr)
    # 2) OpenAI
    if os.getenv("OPENAI_API_KEY"):
        try:
            data = _post_json("https://api.openai.com/v1/chat/completions",
                {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": full_prompt}]},
                headers={"Authorization": "Bearer " + os.getenv("OPENAI_API_KEY")})
            return data["choices"][0]["message"]["content"].strip(), "OpenAI GPT-4o-mini"
        except Exception as e:
            print(f"[LLM] OpenAI failed ({e}), trying next provider...", file=sys.stderr)
    # 3) Hugging Face Inference API
    if os.getenv("HF_TOKEN"):
        try:
            data = _post_json(
                "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.3",
                {"inputs": full_prompt, "parameters": {"max_new_tokens": 300}},
                headers={"Authorization": "Bearer " + os.getenv("HF_TOKEN")}, timeout=60)
            text = data[0]["generated_text"][len(full_prompt):] if isinstance(data, list) else str(data)
            return text.strip(), "Hugging Face Mistral-7B-Instruct"
        except Exception as e:
            print(f"[LLM] Hugging Face failed ({e}).", file=sys.stderr)
    return None, None

def salary_str(career):
    """'~14 LPA' normally, 'Variable' for Entrepreneur (avg = 0.0)."""
    return f"~Rs {career['avg_salary_inr_lpa']:.0f} LPA" if career["avg_salary_inr_lpa"] > 0 else "Variable income"

def offline_generate(prompt, top_careers, qa_hit, user_text):
    """Offline 'LLM' — composes the answer from retrieved dataset facts only.
    Used when no API key is set, so the project always runs."""
    lines = []
    if qa_hit and qa_hit["score"] >= 0.25:
        lines.append(qa_hit["row"]["answer"])
    if top_careers:
        lines.append("\nBased on what you told me, here are your best matches:")
        for i, (career, score) in enumerate(top_careers, 1):
            lines.append(
                f"\n{i}. {career['career']} — {score:.0f}% match | "
                f"Avg salary {salary_str(career)} "
                f"({career['salary_range_inr_lpa']} LPA) | Growth: {career['growth_outlook']}"
                f"\n   {career['description']}"
                f"\n   Skills to learn: {career['skills_required']}"
                f"\n   Roadmap: {career['roadmap']}"
            )
        lines.append("\nWant me to compare two of these, or tell you the salary / "
                    "roadmap of one in detail? Just ask, e.g. 'salary of data scientist'.")
    if not lines:
        lines.append("I can help you pick a career! Tell me what you like — for example "
                     "'I like maths and coding', 'I love drawing', or 'I want a government "
                     "job'. Or type 'quiz' and I will ask you 5 quick questions.")
    return "\n".join(lines)

# ---------------------------------------------------------------------------
# 4. CHAT ENGINE  (intent detection + career scoring + quiz)
# ---------------------------------------------------------------------------
QUIZ_QUESTIONS = [
    ("What do you enjoy most?", ["Solving puzzles & maths", "Drawing / designing things",
     "Talking to & helping people", "Building things with computers", "Reading & writing"]),
    ("Your favourite school subject?", ["Mathematics", "Art / Design", "Biology",
     "Computer Science", "Commerce / Economics"]),
    ("How do you like to work?", ["Alone, deep focus", "In a creative team",
     "With people, face to face", "With data & machines", "Leading a team"]),
    ("What matters most to you in a job?", ["High salary", "Creativity & freedom",
     "Helping others", "Job security", "Fame / impact"]),
    ("Pick a free-time activity:", ["Coding / gaming", "Sketching / photography",
     "Volunteering / teaching", "Watching tech videos", "Business / trading"]),
]
# quiz option index -> career categories it points to
QUIZ_MAP = [
    ["Technology", "Design", "Healthcare", "Technology", "Business"],
    ["Technology", "Design", "Healthcare", "Technology", "Business"],
    ["Technology", "Design", "Healthcare", "Technology", "Business"],
    ["Business", "Design", "Healthcare", "Government", "Media"],
    ["Technology", "Design", "Healthcare", "Technology", "Business"],
]

ALIASES = {"doctor": "Doctor (MBBS)", "pilot": "Pilot (Commercial)", "ca": "Chartered Accountant (CA)",
           "ias": "Civil Services (IAS / IPS)", "ips": "Civil Services (IAS / IPS)",
           "teacher": "Teacher / Professor", "nurse": "Nurse", "lawyer": "Lawyer / Advocate",
           "chef": "Chef", "architect": "Architect"}

def find_careers_in_text(careers, low):
    """Careers mentioned in free text: full name, base name, or alias word."""
    found = []
    for c in careers:
        base = c["career"].lower().split(" (")[0]
        if base in low or c["career"].lower() in low:
            found.append(c)
    for word, name in ALIASES.items():
        if re.search(r"\b" + re.escape(word) + r"\b", low):
            c = next((x for x in careers if x["career"] == name), None)
            if c and c not in found:
                found.append(c)
    return found

class ChatEngine:
    def __init__(self):
        self.careers = load_careers()
        self.qa = load_qa()
        self.profiles = load_profiles()
        # TF-IDF index over careers + Q&A (RAG retriever)
        self.docs = [c["doc"] for c in self.careers] + [q["doc"] for q in self.qa]
        self.vectors, self.idf = tfidf_vectors(self.docs)
        self.model_name = self._detect_llm()
        self.history = []          # (user, bot) turns
        self.user_profile = defaultdict(str)
        self.quiz_step = 0
        self.quiz_votes = Counter()
        self.in_quiz = False

    def _detect_llm(self):
        if os.getenv("GEMINI_API_KEY"):
            return "Google Gemini 1.5 Flash"
        if os.getenv("OPENAI_API_KEY"):
            return "OpenAI GPT-4o-mini"
        if os.getenv("HF_TOKEN"):
            return "Hugging Face Mistral-7B-Instruct"
        return "Offline mode (dataset-grounded generator — no API key needed)"

    # -- retrieval ---------------------------------------------------------
    def retrieve(self, query, top_n=3):
        qvec = vec_for_query(query, self.idf)
        qtoks = set(tokenize(query))
        scored = []
        for i, v in enumerate(self.vectors):
            s = cosine(qvec, v)
            # Q&A docs: boost when the QUESTION itself shares words with the
            # query (TF-IDF over question+answer dilutes this, e.g. 'doctor'
            # also appears in the 'do not want to be a doctor' question).
            if i >= len(self.careers):
                q = self.qa[i - len(self.careers)]["question"]
                overlap = len(qtoks & set(tokenize(q))) / max(len(qtoks), 1)
                s += 0.4 * overlap
            scored.append((s, i))
        scored.sort(reverse=True)
        out = []
        for score, i in scored[:top_n]:
            if i < len(self.careers):
                out.append({"type": "career", "score": score, "row": self.careers[i]})
            else:
                out.append({"type": "qa", "score": score, "row": self.qa[i - len(self.careers)]})
        return out

    # -- career scoring ----------------------------------------------------
    SYNONYMS = {"drawing": {"design", "art", "sketching"}, "coding": {"programming", "software"},
                "computers": {"coding", "software", "technology"}, "money": {"finance", "business"},
                "helping": {"care", "people", "social"}, "building": {"design", "construction"}}

    def score_careers(self, text):
        """Match % for every career: interest overlap + skill words + TF-IDF."""
        toks = set(tokenize(text))
        for w in list(toks):
            toks |= self.SYNONYMS.get(w, set())
        qvec = vec_for_query(text, self.idf)
        scored = []
        for idx, c in enumerate(self.careers):
            interest_hit = len(toks & set(" ".join(c["interests_list"]).split())) / max(len(c["interests_list"]), 1)
            # also match whole interest phrases ("problem solving", "machine learning")
            phrase_hit = sum(1 for it in c["interests_list"] if it in text.lower()) / max(len(c["interests_list"]), 1)
            skill_hit = sum(1 for s in c["skills_list"] if s.lower() in text.lower()) / max(len(c["skills_list"]), 1)
            tfidf = cosine(qvec, self.vectors[idx])
            score = (0.35 * phrase_hit + 0.25 * interest_hit + 0.15 * skill_hit + 0.25 * tfidf)
            # salary / growth words boost high-growth careers slightly
            scored.append((min(0.99, max(0.05, score * 2.2)), c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(c, s * 100) for s, c in scored]

    def top_careers(self, text, n=3):
        return self.score_careers(text)[:n]

    # -- main reply --------------------------------------------------------
    def reply(self, user_text):
        text = (user_text or "").strip()
        low = text.lower()
        self.history.append(("user", text))

        # greetings / help / exit
        if re.search(r"\b(hi|hello|hey|namaste)\b", low) and len(low) < 20:
            ans = ("Hello! I'm CareerPath AI, your career guide. 👋\n"
                   "Tell me what you like — e.g. 'I like maths and coding', "
                   "'I love drawing', 'I want a government job' — or type "
                   "'quiz' for a 5-question career quiz, or 'top careers' to "
                   "see the highest-paying careers in my dataset.")
            self.history.append(("bot", ans)); return ans
        if low in ("help", "options", "menu"):
            ans = ("You can ask me:\n• 'I like ...' — get your Top-3 career matches"
                   "\n• 'salary of data scientist' — salary & growth"
                   "\n• 'how do I become a doctor?' — full roadmap"
                   "\n• 'quiz' — 5-question career quiz"
                   "\n• 'top careers' / 'compare data scientist vs doctor'")
            self.history.append(("bot", ans)); return ans
        if low in ("quiz", "start quiz", "take quiz"):
            return self._quiz_start()
        if self.in_quiz:
            return self._quiz_answer(low)
        if "top career" in low or "highest paying" in low or "best career" in low:
            top = sorted(self.careers, key=lambda c: c["avg_salary_inr_lpa"], reverse=True)[:5]
            ans = "🏆 Top 5 highest-paying careers in my dataset (India, avg LPA):\n" + "\n".join(
                f"{i}. {c['career']} — ~{c['avg_salary_inr_lpa']:.0f} LPA "
                f"({c['salary_range_inr_lpa']} LPA) | Growth: {c['growth_outlook']}"
                for i, c in enumerate(top, 1))
            ans += "\n\nSalary is only one factor — tell me your interests and I'll check the fit too."
            self.history.append(("bot", ans)); return ans
        if "compare" in low:
            return self._compare(low)

        # RAG: retrieve careers + Q&A, then generate with LLM / offline
        retrieved = self.retrieve(text, top_n=4)
        qa_hit = next((r for r in retrieved if r["type"] == "qa"), None)
        top = self.top_careers(text, n=3)
        # If a Q&A hit names a related career (e.g. drawing -> UI/UX), put it first
        if qa_hit and qa_hit["score"] >= 0.25:
            rel = qa_hit["row"].get("related_career", "")
            rel_c = [c for c in self.careers if c["career"] == rel]
            if rel_c:
                top = [(rel_c[0], 92.0)] + [x for x in top if x[0] != rel_c[0]][:2]
        # If the user named a specific career, put it first
        named = find_careers_in_text(self.careers, low)
        if named:
            top = [(named[0], 95.0)] + [t for t in top if t[0] != named[0]][:2]
        # Drop near-zero matches (e.g. 5-7%) — they mislead more than help
        top = [x for x in top if x[1] >= 20] or top[:1]
        context = "\n".join(
            f"- {r['row'].get('career', r['row'].get('question',''))}: "
            f"{r['row'].get('description', r['row'].get('answer',''))} "
            f"(salary ~{r['row'].get('avg_salary_inr_lpa','')} LPA, "
            f"skills: {r['row'].get('skills_required','')})" for r in retrieved)
        answer, model = call_llm(text, context)
        if answer is None:
            answer = offline_generate(text, top, qa_hit, text)
            model = "Offline mode"
        else:
            # append the grounded Top-3 card so salary/roadmap are always exact
            answer += "\n\n" + offline_generate(text, top, None, text).split(
                "Based on what you told me", 1)[-1] if top else ""
            answer = answer.strip()
        self.history.append(("bot", answer))
        return answer

    def _compare(self, low):
        found = find_careers_in_text(self.careers, low)
        if len(found) < 2:
            return "Tell me two careers to compare, e.g. 'compare data scientist vs doctor'."
        a, b = found[0], found[1]
        return (f"⚖️ {a['career']} vs {b['career']}\n\n"
                f"Salary: {a['career']} ~{a['avg_salary_inr_lpa']:.0f} LPA "
                f"({a['salary_range_inr_lpa']}) vs {b['career']} ~{b['avg_salary_inr_lpa']:.0f} LPA "
                f"({b['salary_range_inr_lpa']})\n"
                f"Growth: {a['growth_outlook']} vs {b['growth_outlook']}\n"
                f"Education: {a['education']} vs {b['education']}\n"
                f"Skills: {a['skills_required']} vs {b['skills_required']}\n\n"
                f"Pick {a['career']} if you love {a['interests']}. "
                f"Pick {b['career']} if you love {b['interests']}.")

    # -- quiz --------------------------------------------------------------
    def _quiz_start(self):
        self.in_quiz = True; self.quiz_step = 0; self.quiz_votes = Counter()
        return self._quiz_ask()

    def _quiz_ask(self):
        q, opts = QUIZ_QUESTIONS[self.quiz_step]
        return (f"📝 Quiz Q{self.quiz_step + 1}/5: {q}\n" +
                "\n".join(f"  {i}. {o}" for i, o in enumerate(opts, 1)) +
                "\nReply with the option number (1-5).")

    def _quiz_answer(self, low):
        m = re.search(r"[1-5]", low)
        if not m:
            return "Please reply with a number 1-5. " + self._quiz_ask()
        choice = int(m.group(0)) - 1
        cat = QUIZ_MAP[self.quiz_step][choice]
        self.quiz_votes[cat] += 1
        self.quiz_step += 1
        if self.quiz_step < len(QUIZ_QUESTIONS):
            return self._quiz_ask()
        self.in_quiz = False
        best_cat = self.quiz_votes.most_common(1)[0][0]
        matches = [c for c in self.careers if c["category"] == best_cat]
        matches = sorted(matches, key=lambda c: c["avg_salary_inr_lpa"], reverse=True)[:3]
        ans = (f"🎯 Quiz result: you lean most towards **{best_cat}** "
               f"(votes: {dict(self.quiz_votes)}).\n\nYour Top-3 in {best_cat}:\n" +
               "\n".join(f"{i}. {c['career']} — ~{c['avg_salary_inr_lpa']:.0f} LPA | "
                         f"{c['description']}\n   Roadmap: {c['roadmap']}"
                         for i, c in enumerate(matches, 1)) +
               "\n\nAsk me about any of these for salary, skills or a full roadmap!")
        self.history.append(("bot", ans)); return ans

    # -- demo / test ---------------------------------------------------------
    def demo(self):
        prompts = [
            "Hello",
            "I like maths and coding",
            "salary of a data scientist",
            "how do I become a doctor?",
            "I love drawing and design",
            "top careers",
            "compare data scientist vs doctor",
        ]
        print(f"CareerPath AI v{VERSION}  |  LLM: {self.model_name}")
        print(f"Loaded: {len(self.careers)} careers, {len(self.qa)} Q&A, "
              f"{len(self.profiles)} sample profiles\n")
        for p in prompts:
            print(f"👤 YOU: {p}\n🤖 BOT: {self.reply(p)}\n{'-'*70}\n")

    def self_test(self):
        checks = [
            ("I like maths and coding", "Data Scientist"),
            ("salary of a data scientist", "14"),
            ("how do I become a doctor", "NEET"),
            ("I love drawing", "UI/UX Designer"),
            ("top careers", "Pilot"),
        ]
        ok = 0
        for prompt, must_contain in checks:
            ans = self.reply(prompt)
            passed = must_contain.lower() in ans.lower()
            ok += passed
            print(f"[{'PASS' if passed else 'FAIL'}] {prompt!r} -> must contain {must_contain!r}")
            if not passed:
                print("   GOT:", ans[:300])
        # quiz test
        self.reply("quiz"); self.reply("1"); self.reply("1"); self.reply("1"); self.reply("1")
        ans = self.reply("1")
        passed = "Quiz result" in ans
        ok += passed
        print(f"[{'PASS' if passed else 'FAIL'}] quiz flow -> 'Quiz result'")
        print(f"\n{ok}/6 checks passed.")
        return ok == 6

# ---------------------------------------------------------------------------
# 5. WEB UI  (single-file: HTML/CSS/JS embedded, stdlib http.server)
# ---------------------------------------------------------------------------
HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CareerPath AI — Career Guidance Chatbot</title>
<style>
*{box-sizing:border-box}body{margin:0;font-family:Segoe UI,Arial,sans-serif;background:#0f172a;color:#e2e8f0}
header{background:linear-gradient(90deg,#4f46e5,#06b6d4);padding:18px 24px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap}
header h1{margin:0;font-size:22px}header p{margin:2px 0 0;opacity:.9;font-size:13px}
.badge{background:rgba(255,255,255,.2);padding:6px 12px;border-radius:20px;font-size:12px}
main{max-width:980px;margin:0 auto;padding:20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:16px}
.card{background:#1e293b;border:1px solid #334155;border-radius:12px;padding:14px}
.card b{color:#7dd3fc}.card small{color:#94a3b8}
#chat{background:#1e293b;border:1px solid #334155;border-radius:14px;padding:16px;height:460px;overflow-y:auto}
.msg{max-width:82%;padding:10px 14px;border-radius:14px;margin:8px 0;white-space:pre-wrap;line-height:1.5;font-size:14px}
.user{background:#4f46e5;margin-left:auto;border-bottom-right-radius:4px}
.bot{background:#334155;border-bottom-left-radius:4px}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.chips button{background:#0e7490;color:#fff;border:0;padding:8px 14px;border-radius:20px;cursor:pointer;font-size:13px}
.chips button:hover{background:#0891b2}
#form{display:flex;gap:8px}
#inp{flex:1;padding:12px;border-radius:10px;border:1px solid #475569;background:#0f172a;color:#fff;font-size:15px}
#form button{padding:12px 22px;border:0;border-radius:10px;background:#4f46e5;color:#fff;font-weight:700;cursor:pointer}
footer{color:#64748b;font-size:12px;text-align:center;padding:14px}
</style></head><body>
<header><div><h1>🎓 CareerPath AI</h1><p>LLM-powered career guidance chatbot — ask in plain English, get a Top-3 career match, salary &amp; roadmap.</p></div><span class="badge" id="model">Loading…</span></header>
<main>
<div class="cards" id="top"></div>
<div id="chat"><div class="msg bot">Hello! I'm CareerPath AI. 👋 Tell me what you like — e.g. “I like maths and coding”, “I love drawing”, or “I want a government job”. Type “quiz” for a 5-question career quiz.</div></div>
<div class="chips">
<button onclick="send('I like maths and coding')">💻 Maths + Coding</button>
<button onclick="send('I love drawing and design')">🎨 Drawing &amp; Design</button>
<button onclick="send('salary of a data scientist')">💰 Data Scientist salary</button>
<button onclick="send('how do I become a doctor?')">🩺 Become a Doctor</button>
<button onclick="send('quiz')">📝 Take the Quiz</button>
<button onclick="send('top careers')">🏆 Top Careers</button>
</div>
<form id="form" onsubmit="event.preventDefault();send(document.getElementById('inp').value)"><input id="inp" placeholder="Ask about any career… e.g. I like biology but not medicine" autocomplete="off"><button>Send ➤</button></form>
</main><footer>Dataset: 36 careers · 40 Q&amp;A · 30 sample profiles — Sources: O*NET 31.0 (U.S. Dept. of Labor) + Kaggle Career Recommender / Skill &amp; Career Recommendation datasets. Salaries are indicative India figures (LPA).</footer>
<script>
async function load(){const r=await fetch('/api/careers');const j=await r.json();
document.getElementById('model').textContent='LLM: '+j.model;
document.getElementById('top').innerHTML=j.top.map(c=>`<div class="card"><b>${c.career}</b><br><small>${c.category} · ~₹${c.avg} LPA · ${c.growth}</small><br>${c.desc}</div>`).join('');}
async function send(t){t=(t||'').trim();if(!t)return;const chat=document.getElementById('chat');
chat.innerHTML+=`<div class="msg user"></div>`;chat.lastChild.textContent=t;document.getElementById('inp').value='';
const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:t})});
const j=await r.json();chat.innerHTML+=`<div class="msg bot"></div>`;chat.lastChild.textContent=j.reply;chat.scrollTop=chat.scrollHeight;}
load();
</script></body></html>"""

ENGINE = None

class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="text/html"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, HTML_PAGE)
        elif self.path == "/api/health":
            self._send(200, json.dumps({"status": "ok", "version": VERSION,
                                        "careers": len(ENGINE.careers)}), "application/json")
        elif self.path == "/api/careers":
            top = sorted(ENGINE.careers, key=lambda c: c["avg_salary_inr_lpa"], reverse=True)[:4]
            self._send(200, json.dumps({"model": ENGINE.model_name, "total_careers": len(ENGINE.careers),
                "top": [{"career": c["career"], "category": c["category"],
                         "avg": c["avg_salary_inr_lpa"], "growth": c["growth_outlook"],
                         "desc": c["description"][:110] + "…"} for c in top]}), "application/json")
        else:
            self._send(404, "Not found", "text/plain")

    def do_POST(self):
        if self.path == "/api/chat":
            n = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(n) or b"{}")
            reply = ENGINE.reply(payload.get("message", ""))
            self._send(200, json.dumps({"reply": reply}), "application/json")
        else:
            self._send(404, "Not found", "text/plain")

    def log_message(self, *a):
        pass  # keep the terminal clean

# ---------------------------------------------------------------------------
# 6. COMMAND-LINE INTERFACE
# ---------------------------------------------------------------------------
def main():
    global ENGINE
    ap = argparse.ArgumentParser(description="CareerPath AI — LLM career guidance chatbot (single file)")
    ap.add_argument("--web", action="store_true", help="Start the web UI")
    ap.add_argument("--port", type=int, default=8000, help="Web port (default 8000)")
    ap.add_argument("--ask", help="Ask one question and exit")
    ap.add_argument("--quiz", action="store_true", help="Start the 5-question quiz in CLI")
    ap.add_argument("--demo", action="store_true", help="Run the scripted demo")
    ap.add_argument("--test", action="store_true", help="Run self-tests")
    args = ap.parse_args()

    ENGINE = ChatEngine()
    if args.test:
        sys.exit(0 if ENGINE.self_test() else 1)
    if args.demo:
        ENGINE.demo(); return
    if args.ask:
        print(ENGINE.reply(args.ask)); return
    if args.web:
        srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
        print(f"\n🎓 CareerPath AI v{VERSION} — web UI running")
        print(f"   Open:  http://localhost:{args.port}")
        print(f"   LLM:   {ENGINE.model_name}")
        print(f"   Data:  {len(ENGINE.careers)} careers, {len(ENGINE.qa)} Q&A, "
              f"{len(ENGINE.profiles)} sample profiles")
        print("   Press Ctrl+C to stop.\n")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped. Bye!")
        return
    # interactive CLI (default)
    print(f"\n🎓 CareerPath AI v{VERSION}  |  LLM: {ENGINE.model_name}")
    print(f"Loaded {len(ENGINE.careers)} careers, {len(ENGINE.qa)} Q&A pairs.")
    print("Ask me anything about careers. Type 'quiz' for the quiz, 'help' for ideas, 'exit' to quit.\n")
    if args.quiz:
        print("🤖 BOT:", ENGINE.reply("quiz"))
    while True:
        try:
            user = input("👤 YOU: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGood luck with your career! 👋"); break
        if user.lower() in ("exit", "quit", "bye"):
            print("🤖 BOT: Good luck — you've got this! 👋"); break
        if not user:
            continue
        print("🤖 BOT:", ENGINE.reply(user), "\n")

if __name__ == "__main__":
    main()
