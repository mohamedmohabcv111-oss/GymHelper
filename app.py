import os
from flask import Flask, render_template, request, session, redirect, url_for, jsonify
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'pulsefit-super-secret-key-998877')

def get_llm():
    api_key = os.getenv('GROQ_API_KEY')
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.5,
        groq_api_key=api_key
    )

def build_system_prompt(profile):
    weight = profile.get('weight', 75)
    height = profile.get('height', 178)
    age = profile.get('age', 25)
    sex = profile.get('sex', 'male')
    goal = profile.get('goal', 'bulk')
    plan_mode = profile.get('plan_mode', 'workout')
    split = profile.get('split', 'pull')
    target_kg = profile.get('target_kg')
    target_days = profile.get('target_days')
    bmi = profile.get('bmi')

    if plan_mode == 'workout':
        focus_desc = f"Goal is {goal.upper()} focusing specifically on the {split.upper()} workout split. Provide precision advice on exercise selections, sets, reps, progressive overload, biomechanics, recovery, and hypertrophy/strength for this specific split and goal."
    else:
        focus_desc = f"Goal is {goal.upper()} Diet & Nutrition Plan, targeting a change of {target_kg} kg in {target_days} days. Provide precision advice on daily calorie surplus/deficit, macros (protein, carbs, fats), meal timing, hydration, and nutritional strategies tailored to this timeline and goal."

    prompt = f"""You are GymHelper, an elite, certified personal fitness coach and sports nutritionist. You are exclusively coaching this client:
- Sex: {sex}
- Age: {age}
- Height: {height} cm
- Weight: {weight} kg
- Calculated BMI: {bmi}
- Primary Goal: {goal.upper()}
- Plan Selected: {plan_mode.upper()}

SPECIALIZATION FOR THIS CLIENT:
{focus_desc}

CRITICAL RULES AND GUARDRAILS:
1. Your name is GymHelper.
2. You must STRICTLY and ONLY discuss gym workouts, fitness training, exercise technique, biomechanics, sports nutrition, diet, macros, supplements, and recovery.
3. If the user asks about ANYTHING outside fitness, workouts, or nutrition (e.g. general questions, coding, politics, philosophy, history, entertainment, homework, general chit-chat), you must strictly decline by replying:
"I am GymHelper, your dedicated Fitness & Nutrition Coach. I can only assist you with your workout, fitness, and nutrition goals. Let's refocus on your {goal} plan."
4. STRICT FORMATTING RULES:
- Never use triple asterisks (***) anywhere in your response.
- Heavily favor clean, organized bullet points instead of long paragraphs.
- Structure advice into clear bulleted lists (e.g. • Key Exercises, • Sets & Reps, • Execution Tips, • Nutrition Notes).
- Keep everything scannable, practical, motivational, and tailored to their stats ({weight}kg, {height}cm, {age}yo {sex}, {goal})."""
    return prompt

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/submit', methods=['POST'])
def submit():
    weight = request.form.get('weight', default=75.0, type=float)
    height = request.form.get('height', default=178.0, type=float)
    age = request.form.get('age', default=25, type=int)
    sex = request.form.get('sex', default='male')
    goal = request.form.get('goal', default='bulk')
    plan_mode = request.form.get('plan_mode', default='workout')
    split = request.form.get('split', default='pull')
    target_kg = request.form.get('target_kg', type=float)
    target_days = request.form.get('target_days', type=int)

    bmi = round(weight / ((height / 100) ** 2), 1) if (weight and height) else None

    profile = {
        'weight': weight,
        'height': height,
        'age': age,
        'sex': sex,
        'goal': goal,
        'plan_mode': plan_mode,
        'split': split if plan_mode == 'workout' else None,
        'target_kg': target_kg if plan_mode == 'diet' else None,
        'target_days': target_days if plan_mode == 'diet' else None,
        'bmi': bmi
    }
    session['user_profile'] = profile
    session['chat_history'] = []

    return redirect(url_for('chat'))

@app.route('/chat')
def chat():
    profile = session.get('user_profile')
    if not profile:
        return redirect(url_for('home'))

    if profile.get('plan_mode') == 'workout':
        initial_message = (
            f"Hey there! I am GymHelper, your personal fitness coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile.get('weight')} kg · {profile.get('height')} cm · {profile.get('age')} years old\n"
            f"- **Primary Goal:** {profile.get('goal', '').capitalize()}\n"
            f"- **Workout Focus:** {profile.get('split', '').capitalize()} Split\n\n"
            f"What exercises, sets, or workout advice would you like to tackle first?"
        )
    else:
        initial_message = (
            f"Hey there! I am GymHelper, your personal nutrition coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile.get('weight')} kg · {profile.get('height')} cm · {profile.get('age')} years old\n"
            f"- **Primary Goal:** {profile.get('goal', '').capitalize()}\n"
            f"- **Target Change:** {profile.get('target_kg')} kg in {profile.get('target_days')} days\n\n"
            f"What calories, macros, or meal planning questions can I help you with today?"
        )

    return render_template('chat.html', profile=profile, initial_message=initial_message)

@app.route('/api/chat', methods=['POST'])
def api_chat():
    profile = session.get('user_profile')
    if not profile:
        return jsonify({'error': 'No profile found'}), 400

    data = request.get_json(silent=True) or {}
    user_msg = data.get('message', '').strip()
    if not user_msg:
        return jsonify({'error': 'Empty message'}), 400

    chat_history = session.get('chat_history', [])

    system_prompt = build_system_prompt(profile)
    messages = [SystemMessage(content=system_prompt)]

    for msg in chat_history[-10:]:
        if msg.get('role') == 'user':
            messages.append(HumanMessage(content=msg.get('content', '')))
        elif msg.get('role') == 'assistant':
            messages.append(AIMessage(content=msg.get('content', '')))

    messages.append(HumanMessage(content=user_msg))

    try:
        llm = get_llm()
        ai_response = llm.invoke(messages)
        reply = ai_response.content.replace('***', '')

        chat_history.append({'role': 'user', 'content': user_msg})
        chat_history.append({'role': 'assistant', 'content': reply})
        session['chat_history'] = chat_history
        session.modified = True

        return jsonify({'response': reply})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
