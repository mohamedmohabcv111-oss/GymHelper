# GymHelper

GymHelper is a responsive, full-stack fitness and sports nutrition web platform built with Python, Flask, and LangChain with Groq LLM integration. The application guides users through an interactive biometric and goal assessment, then connects them to a dedicated, context-aware AI coach named GymHelper that specializes strictly in their personal fitness parameters.

---

## Live Demo & Repository

- **Repository**: [https://github.com/mohamedmohabcv111-oss/GymHelper](https://github.com/mohamedmohabcv111-oss/GymHelper)
- **Deployment Platform**: Vercel Serverless

---

## Key Features

### 1. InBody Biometrics & Goal Onboarding
- **Physical Stats**: Ingestion of Weight (kg), Height (cm), Age, and Biological Sex.
- **Dynamic Body Mass Index (BMI)**: Automatically calculated from weight and height inputs.
- **Target Trajectory**: Choose between Hypertrophy (Bulk) or Caloric Deficit (Cut).
- **Dual Plan Architecture**:
  - **Workout Mode**: Tailored to individual splits including Push, Pull, Legs, and Arms.
  - **Diet Mode**: Computes specific caloric adjustments based on target weight changes (kg) and timeline (days).

### 2. Specialized AI Fitness Coach (GymHelper)
- **Groq High-Speed Inference**: Powered by the `openai/gpt-oss-120b` model running on Groq's high-speed LPU infrastructure via LangChain.
- **Context-Aware Personalization**: Injects user metrics, current goals, and chosen routines into a dynamic system prompt so advice is tailored to the individual.
- **Strict Domain Guardrails**: Hardcoded system boundaries prevent off-topic chatter. GymHelper declines inquiries outside exercise science, biomechanics, nutrition, and recovery.
- **Markdown Formatting Engine**: Parses and renders structured workouts, sets, reps, and nutrition guides into clean lists, bold headers, and responsive tables using Marked.js.
- **Conversational Memory**: Retains session history across interactions so follow-up questions maintain context.

### 3. Clean & Modern Architecture
- **Decoupled Frontend**: All styling is isolated in `static/css/style.css` and `static/js/tailwind-config.js` with zero inline style tags.
- **Mobile-First Responsive Design**: Optimized message bubbles with automatic word-wrapping and touch-scrollable tables that fit any smartphone screen.
- **Serverless Fallback**: Features client-side state pass-through to ensure conversational continuity even on stateless serverless platforms.

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Backend Framework** | Python 3, Flask, Jinja2 |
| **AI Orchestration** | LangChain, LangChain Core, LangChain Groq |
| **Inference Engine** | Groq API (`openai/gpt-oss-120b`) |
| **Frontend Styling** | Tailwind CSS, Custom CSS (`style.css`), Material Symbols |
| **Markdown Parser** | Marked.js |
| **Deployment** | Vercel (`vercel.json` Python runtime) |
| **Environment Management** | Python Dotenv, Virtual Environment (`venv`) |

---

## Project Structure

```text
GymHelper/
├── .gitignore               # Excludes secrets (.env) and virtual environments
├── .env.example             # Template for required environment variables
├── README.md                # Comprehensive documentation
├── requirements.txt         # Pinned Python package dependencies
├── vercel.json              # Serverless deployment configuration for Vercel
├── app.py                   # Central Flask backend, API endpoints, and AI prompt logic
├── static/
│   ├── css/
│   │   └── style.css        # Clean decoupled stylesheet (fonts, components, tables)
│   └── js/
│       └── tailwind-config.js # Custom design tokens and theme configuration
└── templates/
    ├── index.html           # Biometric onboarding and goal selection form
    └── chat.html            # Real-time mobile-responsive live coach chat interface
```

---

## Getting Started

### Prerequisites

- Python 3.10 or higher
- A free Groq API key from [https://console.groq.com/](https://console.groq.com/)
- Git installed on your machine

### 1. Clone the Repository

```bash
git clone https://github.com/mohamedmohabcv111-oss/GymHelper.git
cd GymHelper
```

### 2. Set Up a Virtual Environment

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

### 3. Install Required Packages

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a file named `.env` in the root folder:

```env
GROQ_API_KEY=your_groq_api_key_here
SECRET_KEY=your_custom_secret_key_here
```

*Note: The `.env` file is protected by `.gitignore` and is never pushed to public repositories.*

### 5. Launch the Application

```bash
python app.py
```

Open your browser and navigate to:
```text
http://127.0.0.1:5000
```

---

## How It Works

1. **Step 1 - Collect Stats**: The user enters their weight, height, age, biological sex, target goal (Bulk vs. Cut), and selected program (Workout Split vs. Diet Plan).
2. **Step 2 - Data Packaging**: The form submits data to `/submit` via `POST`. Flask stores the profile in memory and computes BMI.
3. **Step 3 - Personalized AI Session**: The browser redirects to `/chat`. GymHelper loads the user parameters into an active `SystemMessage` prompt.
4. **Step 4 - Real-Time Coaching**: When the user asks a question, JavaScript sends an asynchronous `POST` request to `/api/chat`. The backend calls Groq and streams back structured, actionable advice.

---

## Deploying to Vercel

1. Push your code to GitHub.
2. Log in to [Vercel](https://vercel.com/) and click **Add New Project** -> **Import** your GymHelper repository.
3. In **Settings** -> **Environment Variables**, add:
   - **Key**: `GROQ_API_KEY`
   - **Value**: Your Groq API key (`gsk_...`)
4. Click **Deploy**. Vercel will build and serve the application using the configuration in `vercel.json`.

---

## Security & Best Practices

- **Zero Secret Exposure**: `.env` and sensitive credentials are fully excluded from version control.
- **Fail-Safe Fallbacks**: The chat endpoint includes fallback state handling in case serverless instances lose session context across invocations.
- **Input Sanitization**: Responses are scrubbed of unrendered formatting artifacts to maintain clean, readable output across all screen sizes.

---

## License

This project is open-source and available under the MIT License.
