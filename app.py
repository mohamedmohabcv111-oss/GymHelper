import os
from flask import Flask, render_template, request, session, redirect, url_for, jsonify
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

# Step 1: Load environment variables (like GROQ_API_KEY from .env)
load_dotenv()

# Step 2: Create our Flask website application
app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'my-simple-gym-secret-key')


# Step 3: Helper function to connect to the Groq AI
def get_ai_model():
    api_key = os.getenv('GROQ_API_KEY')
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.5,
        groq_api_key=api_key
    )


# Step 4: Helper function to create instructions for the AI coach
def create_coach_instructions(profile):
    weight = profile.get('weight')
    height = profile.get('height')
    age = profile.get('age')
    sex = profile.get('sex')
    goal = profile.get('goal')
    plan_mode = profile.get('plan_mode')
    split = profile.get('split')
    target_kg = profile.get('target_kg')
    target_days = profile.get('target_days')
    bmi = profile.get('bmi')

    # What the user wants to focus on
    if plan_mode == 'workout':
        focus = f"The user wants to {goal.upper()} using a {split.upper()} workout split. Give expert advice on exercises, sets, reps, and form."
    else:
        focus = f"The user wants to {goal.upper()} using a diet plan, aiming to change {target_kg} kg in {target_days} days. Give expert advice on meals, calories, and macros."

    # Instructions telling the AI how to behave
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


# Step 5: Home page route (shows the stats form)
@app.route('/')
def home():
    return render_template('index.html')


# Step 6: Form submit route (saves the user stats, then sends user to chat)
@app.route('/submit', methods=['POST'])
def submit():
    # Read the values submitted from the HTML form
    weight = float(request.form.get('weight', 75))
    height = float(request.form.get('height', 178))
    age = int(request.form.get('age', 25))
    sex = request.form.get('sex', 'male')
    goal = request.form.get('goal', 'bulk')
    plan_mode = request.form.get('plan_mode', 'workout')
    split = request.form.get('split', 'pull')
    target_kg = request.form.get('target_kg', type=float)
    target_days = request.form.get('target_days', type=int)

    # Calculate BMI: weight in kg / (height in meters squared)
    height_in_meters = height / 100
    bmi = round(weight / (height_in_meters * height_in_meters), 1)

    # Save the user info in a simple dictionary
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

    # Store in session (Flask's temporary memory for this user)
    session['user_profile'] = user_profile
    session['chat_history'] = []

    # Redirect to the chat page
    return redirect(url_for('chat'))


# Step 7: Chat page route (shows the chat screen)
@app.route('/chat')
def chat():
    profile = session.get('user_profile')

    # If the user visits /chat without filling the form first, send them home
    if not profile:
        return redirect(url_for('home'))

    # Create the first welcome message based on their choice
    if profile['plan_mode'] == 'workout':
        welcome_message = (
            f"Hey there! I am GymHelper, your personal fitness coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile['weight']} kg · {profile['height']} cm · {profile['age']} years old\n"
            f"- **Primary Goal:** {profile['goal'].capitalize()}\n"
            f"- **Workout Focus:** {profile['split'].capitalize()} Split\n\n"
            f"What exercises, sets, or workout advice would you like to tackle first?"
        )
    else:
        welcome_message = (
            f"Hey there! I am GymHelper, your personal nutrition coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile['weight']} kg · {profile['height']} cm · {profile['age']} years old\n"
            f"- **Primary Goal:** {profile['goal'].capitalize()}\n"
            f"- **Target Change:** {profile['target_kg']} kg in {profile['target_days']} days\n\n"
            f"What calories, macros, or meal planning questions can I help you with today?"
        )

    return render_template('chat.html', profile=profile, initial_message=welcome_message)


# Step 8: API chat route (receives user message, calls Groq AI, returns AI answer)
@app.route('/api/chat', methods=['POST'])
def api_chat():
    profile = session.get('user_profile')
    if not profile:
        return jsonify({'error': 'Profile not found'}), 400

    # Get the text message sent by JavaScript
    data = request.get_json() or {}
    user_message = data.get('message', '').strip()

    if not user_message:
        return jsonify({'error': 'Message was empty'}), 400

    # Prepare message list for LangChain
    instructions = create_coach_instructions(profile)
    messages = [SystemMessage(content=instructions)]

    # Add past conversation history (up to last 10 messages)
    chat_history = session.get('chat_history', [])
    for item in chat_history[-10:]:
        if item['role'] == 'user':
            messages.append(HumanMessage(content=item['content']))
        else:
            messages.append(AIMessage(content=item['content']))

    # Add current user message
    messages.append(HumanMessage(content=user_message))

    # Ask the Groq AI
    try:
        model = get_ai_model()
        result = model.invoke(messages)
        ai_reply = result.content.replace('***', '')

        # Save to history
        chat_history.append({'role': 'user', 'content': user_message})
        chat_history.append({'role': 'assistant', 'content': ai_reply})
        session['chat_history'] = chat_history
        session.modified = True

        # Send answer back to browser
        return jsonify({'response': ai_reply})

    except Exception as error:
        return jsonify({'error': str(error)}), 500


# Run website when starting python app.py
if __name__ == '__main__':
    app.run(debug=True, port=5000)
