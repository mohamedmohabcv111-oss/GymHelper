# GymHelper

GymHelper is an AI-powered fitness and sports nutrition web platform designed to provide personalized, highly specialized coaching based on individual user biometrics and fitness targets. Built with Python, Flask, and LangChain with Groq LLM integration, the platform bridges the gap between static gym spreadsheets and interactive, real-time personal training.

---

## Overview

Most generic fitness applications offer one-size-fits-all routines that fail to adapt to a user's exact physical stats, caloric targets, or training split preferences. 

GymHelper addresses this by taking a user through a guided biometric assessment, analyzing their physical parameters (Height, Weight, Age, Biological Sex, and calculated BMI), and pairing them with a dedicated AI coach that strictly tailors its guidance to their chosen path—whether that is building muscle on a targeted Push workout split or executing a controlled caloric deficit diet plan over 60 days.

---

## Core Capabilities

### 1. InBody Biometrics & Dynamic Goal Profiling
- **Biometric Assessment**: Collects body weight (kg), height (cm), age, and biological sex.
- **Automated Body Mass Index (BMI)**: Computes the user's BMI in real time to inform nutritional and training recommendations.
- **Goal Trajectory Selection**:
  - **Bulk (Hypertrophy)**: Focused on progressive overload, surplus nutrition, and muscular development.
  - **Cut (Fat Loss)**: Focused on sustainable caloric deficits, muscle preservation, and macro balance.
- **Modality Customization**:
  - **Workout Mode**: Deep specialization across specific training splits including Push, Pull, Legs, and Arms.
  - **Diet Mode**: Calculates precise caloric adjustments and timelines based on targeted kilograms to gain or lose within a specified timeframe.

### 2. Specialized AI Coach (GymHelper)
- **High-Speed Inference**: Powered by Groq's high-performance LLM infrastructure (`openai/gpt-oss-120b`) via LangChain for near-instant responses.
- **Personalized Context Injection**: The user's biometric data and chosen split are fed directly into the coach's system instructions, ensuring every answer is calibrated to their numbers.
- **Strict Domain Guardrails**: Hardcoded rules prevent the assistant from straying into general conversation, coding, or unrelated subjects. It politely but firmly declines any inquiry outside exercise science, biomechanics, nutrition, and recovery.
- **Markdown Text Formatting**: Automatically structures workouts, sets, reps, and dietary advice into bullet points, bold key terms, and scannable tables using Marked.js.
- **Session Memory**: Retains conversation history so users can ask contextual follow-ups without repeating their stats.

### 3. Responsive, Modern User Interface
- **Clean Decoupled Architecture**: All styling is maintained in dedicated stylesheets and theme scripts with zero inline style tags in the HTML.
- **Mobile-First Responsiveness**: Designed to fit smartphone displays with automated word-wrapping, touch-scrollable data tables, and an anchored input bar that remains accessible regardless of chat length.
- **Fail-Safe Serverless Operation**: Features client-side state pass-through to ensure conversational continuity even on stateless cloud platforms.

---

## Technical Stack

| Layer | Technology |
|---|---|
| **Backend Framework** | Python 3, Flask, Jinja2 |
| **AI Framework** | LangChain, LangChain Core, LangChain Groq |
| **Language Model** | Groq API (`openai/gpt-oss-120b`) |
| **Frontend** | HTML5, Tailwind CSS, Custom CSS (`style.css`), Vanilla JavaScript |
| **Markdown Parser** | Marked.js |
| **Deployment Runtime** | Vercel Serverless Python |

---

## System Architecture & User Flow

```text
User enters biometrics & goals (index.html)
        ↓
Flask captures parameters via POST (/submit)
        ↓
Calculates BMI & constructs user profile
        ↓
User is routed to live coaching portal (/chat)
        ↓
User sends questions via asynchronous fetch (/api/chat)
        ↓
Backend bundles profile + memory history + strict guardrails
        ↓
Groq LLM generates tailored workout or diet breakdown
        ↓
Marked.js renders clean, formatted response on screen
```

---

## Author & Project Info

GymHelper was designed and developed as a modern, interactive sports science and AI coaching web application.
