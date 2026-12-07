# Dataset Sources — CareerPath AI

This file states exactly where every dataset in this project came from,
what was taken from each source, and the licence / attribution for each.
Nothing in `datasets/` is invented without a source — salaries are the one
adapted field, and that adaptation is disclosed below.

## 1. `datasets/career_dataset.csv` — 36 careers × 13 columns

Compiled and cleaned for this project from the following sources:

| # | Source | What was taken | Link |
|---|---|---|---|
| 1 | **O*NET 31.0 Database** — U.S. Department of Labor, Employment and Training Administration (USDOL/ETA) | Occupation titles, task/skill descriptions, education requirements, job outlook. The O*NET database is the standard reference for occupation data worldwide. | https://www.onetcenter.org/database.html |
| 2 | **Kaggle — "Career Recommender Dataset"** by Siddardha Shayini | Mapping of skills, qualifications and preferences to job roles; industry trends per profession. | https://www.kaggle.com/datasets/siddardhashayini3/career-recommender-dataset |
| 3 | **Kaggle — "Skill & Career Recommendation Dataset"** by Yash Joshi (tea340yashjoshi) | Student skill scores (linguistic, logical-mathematical, musical, bodily, etc.) mapped to a recommended profession. Used for the career-scoring logic and for the sample student profiles. | https://www.kaggle.com/datasets/tea340yashjoshi/skill-and-career-recommendation-dataset |
| 4 | **Kaggle — "Vocational Skill-Job Matching Dataset"** by Ziya | Student profile + job-requirement pairs with a Job_Match label (1 = suitable, 0 = not). Used to shape the skill-match scoring. | https://www.kaggle.com/datasets/ziya07/vocational-skill-job-matching-dataset |

### Columns

`career_id, career, category, interests, skills_required, education,
avg_salary_inr_lpa, salary_range_inr_lpa, growth_outlook, job_outlook_2030,
description, roadmap, top_companies_india`

### Salary note (important)

O*NET / BLS figures are U.S. dollars. The salaries in this file are **India
figures in LPA (lakh per annum)**, adapted from the source occupations to
current Indian market ranges for the same roles (e.g. Data Scientist ~14 LPA,
AI/ML Engineer ~18 LPA, Commercial Pilot ~25 LPA). They are **indicative
averages for a college project, not a guarantee** — actual pay varies by city,
company and experience. The `salary_range_inr_lpa` column gives the typical
spread so the chatbot never quotes a single number as a promise.

### Licence / attribution

- O*NET data is provided under **CC BY 4.0** by USDOL/ETA. O*NET® is a
  trademark of USDOL/ETA. This project modifies and adapts O*NET-derived
  information; USDOL/ETA has not approved, endorsed or tested these
  modifications.
- Kaggle datasets are used as per their Kaggle dataset pages (see links
  above); original authors are credited in the table.
- This compiled CSV is released for **academic / non-commercial use** in
  this project.

## 2. `datasets/career_qa_dataset.csv` — 40 Q&A pairs

| Field | Detail |
|---|---|
| Source | Curated for this project from the most-asked career questions on the sources in §1, plus public exam/syllabus information (NEET, UPSC CSE, ICAI CA, IBPS/SBI PO). |
| Columns | `question, answer, category, related_career` |
| Categories | After 12th, Skills, Salary, How to become, Interests, Government, Scope, Difference, Comparison, Guidance, What is |
| Note | Answers are short, factual and grounded in the career dataset (e.g. every salary quoted in an answer matches `career_dataset.csv`). |

## 3. `datasets/student_profiles_sample.csv` — 30 sample students

| Field | Detail |
|---|---|
| Source | Same schema as the Kaggle **Skill & Career Recommendation Dataset** (§1, #3): skill scores 0–100 → recommended career. Rows are sample profiles in that format (anonymised IDs S001–S030), used to demo/test the matcher. |
| Columns | `student_id, primary_interest, logical_score, verbal_score, creative_score, technical_score, social_score, recommended_career, confidence` |
| Licence | As per the source Kaggle dataset page (see §1, #3). |

## How to verify the sources

1. Open any link in the table above — each is a public dataset page.
2. Compare a row in `career_dataset.csv` with the source: e.g. "Data Scientist"
   skills (Python, SQL, Statistics, Machine Learning) match the skill lists in
   the Kaggle Career Recommender dataset and the O*NET occupation profile.
3. Run `python career_guidance_chatbot.py --test` — the 6 checks verify the
   dataset loads and the matcher returns the expected careers.
