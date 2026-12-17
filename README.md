# GymHelper

GymHelper is an AI-powered fitness and sports nutrition web platform built with Python, Flask, LangChain, Groq, and Gemini embeddings. It pairs a guided biometric onboarding flow with a tool-using AI coach and a Retrieval-Augmented Generation (RAG) sports science knowledge base.

---

## Overview

Generic fitness apps often give unverified, one-size-fits-all advice. GymHelper collects a user's physical stats (Weight, Height, Age, Biological Sex, Activity Level, and calculated BMI) and connects them to an agentic AI coach that computes exact targets with Python tools, verifies goal safety, validates meal plans against macro and calorie targets, and cites curated training and nutrition notes.

---

## Core Capabilities

### 1. InBody Biometrics & Dynamic Goal Profiling
- **Biometric Assessment**: Collects body weight (kg), height (cm), age, biological sex, and activity level (`sedentary`, `light`, `moderate`, `active`, `very_active`).
- **Automated Body Mass Index (BMI)**: Computes and validates BMI server-side on submission and weight updates.
- **Goal Trajectory Selection**:
  - **Bulk (Hypertrophy)**: Focused on progressive overload, lean surplus nutrition, and muscular development.
  - **Cut (Fat Loss)**: Focused on sustainable caloric deficits, muscle preservation, and macro balance.
- **Modality Customization**:
  - **Workout Mode**: Supports **Full Body**, **Pull**, **Push**, **Legs**, and **Arms** splits.
  - **Diet Mode**: Accepts target weight change (kg) and timeframe (days) to calculate daily calorie and macro budgets.

### 2. Agentic Plan Builder (`agent/tools.py`, `agent/loop.py`)
- **Tool-Using Coach**: Powered by Groq (`openai/gpt-oss-120b`) via LangChain in a bounded multi-step tool loop (`run_agent`).
- **Deterministic Math & Validation**:
  - `calculate_targets` — Computes Mifflin-St Jeor BMR, activity-adjusted TDEE, daily calories, and protein/fat/carb targets.
  - `check_goal_safety` — Blocks calorie plans for users under 18, flags unsafe weekly weight-change rates, and rejects sub-BMR calorie targets.
  - `search_foods` & `search_exercises` — Queries curated JSON datasets (`data/foods.json`, `data/exercises.json`) including Full Body programming.
  - `validate_plan` — Checks one-day meal plans against target calories (±5%) and minimum protein (≥90%) before presenting them.
  - `update_profile` — Updates body weight and recalculates BMI mid-conversation.
- **Visible Tool Trace**: Renders tool-call chips above coach replies in the chat UI so users can see which checks and lookups ran.
- **Strict Domain Guardrails**: Politely declines off-topic requests outside fitness, workouts, nutrition, and recovery.

### 3. RAG Knowledge Search (`agent/rag.py`, `knowledge/`)
- **Grounded Reference Notes**: Searches curated Markdown notes in `knowledge/` (`exercise_form.md`, `nutrition_basics.md`, `recovery_and_progression.md`) and cites the source file.
- **Zero-Database Serverless Index**: Uses `gemini-embedding-2` (768-dim) vectors pre-built into `data/index.json` with cosine similarity in plain Python, plus automatic keyword-overlap fallback when the index or `GEMINI_API_KEY` is unavailable.

### 4. Responsive, Hardened User Interface
- **Safe Markdown Rendering**: Parses replies with Marked.js and sanitizes HTML output with DOMPurify.
- **Stateless Serverless Continuity**: Caps cookie-stored history under ~4 KB and passes client profile state cleanly across requests, with friendly HTTP `429` rate-limit handling.
- **Mobile-First Layout**: Uses `100dvh` viewport height, horizontally scrollable tables, and scoped focus styles.

---

## Technical Stack

| Layer | Technology |
|---|---|
| **Backend Framework** | Python 3, Flask, Jinja2 |
| **AI Agent & LLM** | LangChain, LangChain Core, LangChain Groq (`openai/gpt-oss-120b`), OpenRouter fallback (`openrouter/free`) |
| **RAG & Embeddings** | Gemini Embeddings (`gemini-embedding-2`, 768-dim) + static JSON index (`data/index.json`) |
| **Frontend** | HTML5, Tailwind CSS (CDN), Custom CSS (`style.css`), Vanilla JavaScript |
| **Markdown & Security** | Marked.js + DOMPurify |
| **Deployment Runtime** | Vercel Serverless Python (`@vercel/python`) |

---

## Project Structure

```text
GymHelper/
├── app.py                     # Flask routes, profile normalization, session capping, prompt & API
├── requirements.txt           # Python dependencies
├── vercel.json                # Vercel serverless routing
├── .env.example               # Template for required environment variables
├── agent/
│   ├── tools.py               # BMR/TDEE/macro targets, safety rules, food/exercise/plan tools
│   ├── loop.py                # Bounded tool-calling agent loop
│   └── rag.py                 # search_knowledge tool (Gemini embeddings + keyword fallback)
├── data/
│   ├── foods.json             # Nutritional values per 100 g
│   ├── exercises.json         # Exercises across Full Body, Pull, Push, Legs, and Arms
│   └── index.json             # Pre-computed embedding vectors for RAG
├── knowledge/
│   ├── exercise_form.md       # Compound & isolation lift mechanics
│   ├── nutrition_basics.md    # Energy balance, protein, carbs, fats, hydration
│   └── recovery_and_progression.md  # Progressive overload, volume, sleep, deloads
├── scripts/
│   └── build_index.py         # Builds data/index.json from knowledge/*.md
├── static/
│   ├── css/style.css          # Custom fonts, chat bubbles, markdown/table styling
│   └── js/tailwind-config.js  # Custom light color palette and typography tokens
├── templates/
│   ├── index.html             # Biometric & goal onboarding form
│   └── chat.html              # Live AI coaching chat portal with tool-trace chips
└── tests/
    └── test_gymhelper.py      # Unit & integration tests (unittest)
```

---

## System Architecture & User Flow

```text
User enters biometrics, activity level & goal (index.html)
        ↓
POST /submit validates inputs, computes BMI & redirects to /chat
        ↓
User sends a message via fetch (/api/chat)
        ↓
Backend loads validated profile + trimmed history + system rules
        ↓
run_agent() invokes Groq LLM with tools:
  ├── check_goal_safety / calculate_targets / validate_plan / update_profile
  ├── search_foods / search_exercises (data/*.json)
  └── search_knowledge (data/index.json or knowledge/*.md fallback)
        ↓
Sanitized Markdown reply & tool trace chips render in chat.html
```

---

## Local Setup & Usage

1. **Create & activate a virtual environment, then install dependencies:**
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in your keys:
   ```env
   GROQ_API_KEY=your_groq_api_key
   OPENROUTER_API_KEY=your_openrouter_api_key
   OPENROUTER_MODEL=openrouter/free
   SECRET_KEY=your_random_secret_key
   GEMINI_API_KEY=your_gemini_api_key
   ```
   - `GROQ_API_KEY` is required for primary chat inference.
   - `OPENROUTER_API_KEY` is optional; when set, GymHelper automatically switches to OpenRouter free models (`OPENROUTER_MODEL`, default `openrouter/free`) if Groq returns a rate-limit error (HTTP 429).
   - `GEMINI_API_KEY` is optional (required only for semantic vector search; otherwise `search_knowledge` uses keyword fallback).

3. ***(Optional)* Rebuild the RAG vector index after editing `knowledge/*.md`:**
   ```powershell
   .\.venv\Scripts\python.exe -m scripts.build_index
   ```

4. **Run the development server:**
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```
   Open **http://127.0.0.1:5000** in your browser.

---

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Vercel Deployment

`vercel.json` routes all requests to `app.py` using `@vercel/python`. Add `GROQ_API_KEY`, `SECRET_KEY`, and (optionally) `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`, and `GEMINI_API_KEY` in **Vercel Project Settings → Environment Variables**, and ensure `data/index.json` is committed for serverless RAG search.
