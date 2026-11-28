# GymHelper

GymHelper is an intelligent, full-stack fitness and sports nutrition web application built with Python, Flask, and LangChain Groq. It collects user biometric data and fitness objectives through an interactive frontend, then pairs the user with an AI coach strictly specialized in their specific goals and workout splits.

---

## Features

- **Biometric Profile Ingestion**: Captures height, weight, age, and biological sex, calculating body mass index (BMI) automatically.
- **Goal-Driven Programming**: Allows users to select between Hypertrophy (Bulk) and Caloric Deficit (Cut) pathways.
- **Adaptive Pathways**:
  - **Workout Mode**: Deep focus on individual splits including Push, Pull, Legs, and Arms.
  - **Diet Mode**: Computes required calorie adjustment based on target weight changes and timelines.
- **AI Coach (Groq-Powered)**: Integrated with Groq's high-performance LLM infrastructure using LangChain for low-latency, context-aware responses.
- **Domain Guardrails**: Strict system instructions restrict the model to exercise science, technique, biomechanics, sports nutrition, and recovery, actively filtering off-topic discussions.
- **Markdown Response Formatting**: Automatically formats exercise regimens, sets, reps, and meal plans into scannable lists, bold headers, and structured tables.
- **Responsive Architecture**: Built with a decoupled design where CSS and JavaScript are separated into static assets without inline style tags.

---

## Tech Stack

- **Backend**: Python 3, Flask, Jinja2
- **AI Framework**: LangChain, LangChain Core, LangChain Groq
- **LLM Provider**: Groq API
- **Frontend**: HTML5, Tailwind CSS, Vanilla JavaScript, Marked.js
- **Environment Management**: Python Dotenv, Virtual Environment

---

## Project Structure

```text
GymHelper/
├── .gitignore
├── README.md
├── requirements.txt
├── app.py
├── static/
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── tailwind-config.js
└── templates/
    ├── index.html
    └── chat.html
```

---

## Installation and Setup

### 1. Prerequisites

- Python 3.10 or higher
- Git

### 2. Clone the Repository

```bash
git clone https://github.com/mohamedmohabcv111-oss/GymHelper.git
cd GymHelper
```

### 3. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Configuration

Create a `.env` file in the root directory:

```env
GROQ_API_KEY=your_actual_groq_api_key
SECRET_KEY=your_secure_secret_key
```

Note: `.env` is listed in `.gitignore` to ensure credentials remain private and never committed to version control.

---

## Running the Application

Start the Flask development server:

```bash
python app.py
```

Open your browser and navigate to:

```text
http://127.0.0.1:5000
```

1. Enter your weight, height, age, and sex.
2. Choose your goal (Bulk or Cut).
3. Select your workout split or diet parameters.
4. Click **Submit & Start with AI Coach** to chat directly with GymHelper.

---

## License

This project is licensed under the MIT License.
