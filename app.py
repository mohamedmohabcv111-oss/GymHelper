import os
from flask import Flask, render_template, request, session, redirect, url_for, jsonify
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'my-simple-gym-secret-key')


def get_ai_model():
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY! Please add it to your Vercel Environment Variables.")
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.5,
        groq_api_key=api_key
    )


def create_coach_instructions(profile):
    weight = profile.get('weight', 75)
    height = profile.get('height', 178)
    age = profile.get('age', 25)
    sex = profile.get('sex', 'male')
    goal = profile.get('goal', 'bulk')
    plan_mode = profile.get('plan_mode', 'workout')
    split = profile.get('split', 'pull')
    target_kg = profile.get('target_kg', 4)
    target_days = profile.get('target_days', 60)
    bmi = profile.get('bmi', 23.7)

    if plan_mode == 'workout':
        focus = f"The user wants to {str(goal).upper()} using a {str(split).upper()} workout split. Give expert advice on exercises, sets, reps, and form."
    else:
        focus = f"The user wants to {str(goal).upper()} using a diet plan, aiming to change {target_kg} kg in {target_days} days. Give expert advice on meals, calories, and macros."

    instructions = f"""You are GymHelper, an expert fitness coach and nutritionist.
Here is the client's information:
- Sex: {sex}
- Age: {age} years old
- Height: {height} cm
- Weight: {weight} kg
- BMI: {bmi}
- Goal: {goal}
- Plan: {plan_mode}

Focus for this client:
{focus}

IMPORTANT RULES:
1. Your name is GymHelper.
2. Only answer questions about fitness, workouts, gym exercises, nutrition, diet, and recovery.
3. If the user asks about anything else (like school, coding, politics, or general chat), politely say:
   "I am GymHelper, your dedicated Fitness & Nutrition Coach. I can only assist you with your workout, fitness, and nutrition goals. Let's refocus on your plan."
4. Do not use triple asterisks (***).
5. Use easy-to-read bullet points instead of long paragraphs."""

    return instructions


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/submit', methods=['POST'])
def submit():
    weight = float(request.form.get('weight', 75))
    height = float(request.form.get('height', 178))
    age = int(request.form.get('age', 25))
    sex = request.form.get('sex', 'male')
    goal = request.form.get('goal', 'bulk')
    plan_mode = request.form.get('plan_mode', 'workout')
    split = request.form.get('split', 'pull')
    target_kg = request.form.get('target_kg', type=float)
    target_days = request.form.get('target_days', type=int)

    height_in_meters = height / 100
    bmi = round(weight / (height_in_meters * height_in_meters), 1)

    user_profile = {
        'weight': weight,
        'height': height,
        'age': age,
        'sex': sex,
        'goal': goal,
        'plan_mode': plan_mode,
        'split': split,
        'target_kg': target_kg,
        'target_days': target_days,
        'bmi': bmi
    }

    session['user_profile'] = user_profile
    session['chat_history'] = []

    return redirect(url_for('chat'))


@app.route('/chat')
def chat():
    profile = session.get('user_profile') or {
        'weight': 75,
        'height': 178,
        'age': 25,
        'sex': 'male',
        'goal': 'bulk',
        'plan_mode': 'workout',
        'split': 'pull',
        'target_kg': 4,
        'target_days': 60,
        'bmi': 23.7
    }

    if profile.get('plan_mode') == 'workout':
        welcome_message = (
            f"Hey there! I am GymHelper, your personal fitness coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile.get('weight')} kg · {profile.get('height')} cm · {profile.get('age')} years old\n"
            f"- **Primary Goal:** {str(profile.get('goal', 'bulk')).capitalize()}\n"
            f"- **Workout Focus:** {str(profile.get('split', 'pull')).capitalize()} Split\n\n"
            f"What exercises, sets, or workout advice would you like to tackle first?"
        )
    else:
        welcome_message = (
            f"Hey there! I am GymHelper, your personal nutrition coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile.get('weight')} kg · {profile.get('height')} cm · {profile.get('age')} years old\n"
            f"- **Primary Goal:** {str(profile.get('goal', 'cut')).capitalize()}\n"
            f"- **Target Change:** {profile.get('target_kg', 4)} kg in {profile.get('target_days', 60)} days\n\n"
            f"What calories, macros, or meal planning questions can I help you with today?"
        )

    return render_template('chat.html', profile=profile, initial_message=welcome_message)


@app.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.get_json(silent=True) or {}
    user_message = data.get('message', '').strip()

    if not user_message:
        return jsonify({'error': 'Message was empty'}), 400

    profile = data.get('profile') or session.get('user_profile') or {
        'weight': 75,
        'height': 178,
        'age': 25,
        'sex': 'male',
        'goal': 'bulk',
        'plan_mode': 'workout',
        'split': 'pull',
        'target_kg': 4,
        'target_days': 60,
        'bmi': 23.7
    }

    instructions = create_coach_instructions(profile)
    messages = [SystemMessage(content=instructions)]

    chat_history = session.get('chat_history', [])
    for item in chat_history[-10:]:
        if item.get('role') == 'user':
            messages.append(HumanMessage(content=item.get('content', '')))
        elif item.get('role') == 'assistant':
            messages.append(AIMessage(content=item.get('content', '')))

    messages.append(HumanMessage(content=user_message))

    try:
        model = get_ai_model()
        result = model.invoke(messages)
        ai_reply = result.content.replace('***', '')

        chat_history.append({'role': 'user', 'content': user_message})
        chat_history.append({'role': 'assistant', 'content': ai_reply})
        session['chat_history'] = chat_history
        session.modified = True

        return jsonify({'response': ai_reply})

    except Exception as error:
        return jsonify({'error': str(error)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
