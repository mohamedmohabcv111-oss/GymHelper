import os
from flask import Flask, render_template, request, session, redirect, url_for, jsonify
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

import storage
from agent.compression import (
    compress_history_for_prompt,
    compress_user_input,
    select_tools,
)
from agent.loop import run_agent
from agent.rag import search_knowledge
from agent.tools import (
    ACTIVITY,
    analyze_prs,
    build_grocery_list,
    build_tools,
    normalize_records,
    safety,
    targets,
)

load_dotenv()

app = Flask(__name__)
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'my-simple-gym-secret-key')

VALID_SEX = ('male', 'female')
VALID_GOALS = ('bulk', 'cut')
VALID_MODES = ('workout', 'diet')
VALID_SPLITS = ('full_body', 'pull', 'push', 'legs', 'arms')

DEFAULT_PROFILE = {
    'weight': 75.0,
    'height': 178.0,
    'age': 25,
    'sex': 'male',
    'activity_level': 'moderate',
    'goal': 'bulk',
    'plan_mode': 'workout',
    'split': 'full_body',
    'target_kg': None,
    'target_days': None,
    'bmi': 23.7,
}


def _to_number(value, cast, default, minimum, maximum):
    """Parse and clamp a numeric input safely."""
    try:
        num = cast(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, num))


def normalize_profile(raw):
    """Validate and normalize a user profile from form data, JSON, or session."""
    data = raw or {}
    weight = round(_to_number(data.get('weight'), float, 75.0, 30.0, 300.0), 1)
    height = round(_to_number(data.get('height'), float, 178.0, 100.0, 250.0), 1)
    age = _to_number(data.get('age'), int, 25, 10, 100)

    sex = str(data.get('sex', 'male')).strip().lower()
    if sex not in VALID_SEX:
        sex = 'male'

    activity_level = str(data.get('activity_level', 'moderate')).strip().lower()
    if activity_level not in ACTIVITY:
        activity_level = 'moderate'

    goal = str(data.get('goal', 'bulk')).strip().lower()
    if goal not in VALID_GOALS:
        goal = 'bulk'

    plan_mode = str(data.get('plan_mode', 'workout')).strip().lower()
    if plan_mode not in VALID_MODES:
        plan_mode = 'workout'

    split = str(data.get('split', 'full_body')).strip().lower().replace(' ', '_').replace('-', '_')
    if split not in VALID_SPLITS:
        split = 'full_body'

    if plan_mode == 'diet':
        target_kg = round(_to_number(data.get('target_kg'), float, 4.0, 0.5, 50.0), 1)
        target_days = _to_number(data.get('target_days'), int, 60, 7, 365)
    else:
        target_kg = None
        target_days = None

    bmi = round(weight / (height / 100) ** 2, 1)

    return {
        'weight': weight,
        'height': height,
        'age': age,
        'sex': sex,
        'activity_level': activity_level,
        'goal': goal,
        'plan_mode': plan_mode,
        'split': split,
        'target_kg': target_kg,
        'target_days': target_days,
        'bmi': bmi,
    }


def trim_history(history, max_items=6, max_chars=2000):
    """Keep only recent trimmed text turns so cookie-based payloads stay compact."""
    cleaned = []
    for item in history or []:
        if not isinstance(item, dict):
            continue
        role = item.get('role')
        content = item.get('content')
        if role in ('user', 'assistant') and isinstance(content, str) and content.strip():
            cleaned.append({'role': role, 'content': content.strip()[:500]})

    cleaned = cleaned[-max_items:]
    while cleaned and sum(len(item['content']) for item in cleaned) > max_chars:
        cleaned.pop(0)
    return cleaned


def _resolve_user(fallback_profile=None):
    """Identify the active user from session or cookie, creating a guest record if needed."""
    uid = session.get('user_id') or request.cookies.get('gymhelper_uid')
    user = storage.get_user(uid) if uid else None
    if not user:
        if uid:
            display = 'Guest'
            user_id = uid
        else:
            user_id, display = storage.new_guest_id()
        profile = normalize_profile(fallback_profile or session.get('user_profile'))
        user = storage.upsert_user(user_id, display, profile)
    session['user_id'] = user['user_id']
    return user


def get_ai_model():
    api_key = os.getenv('GROQ_API_KEY')
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY! Please add it to your environment variables.")
    return ChatGroq(
        model="openai/gpt-oss-120b",
        temperature=0.5,
        reasoning_effort="low",
        max_tokens=1100,
        max_retries=0,
        groq_api_key=api_key,
    )


def get_fallback_model():
    api_key = os.getenv('OPENROUTER_API_KEY')
    if not api_key:
        return None
    return ChatOpenAI(
        model=os.getenv('OPENROUTER_MODEL') or 'openrouter/free',
        api_key=api_key,
        base_url='https://openrouter.ai/api/v1',
        temperature=0.5,
        max_tokens=1100,
        max_retries=0,
        default_headers={
            'HTTP-Referer': 'https://gymhelper.vercel.app',
            'X-Title': 'GymHelper',
        },
    )


def create_coach_instructions(profile, display_name='', saved_plans=None):
    split_label = profile['split'].replace('_', ' ').upper()
    activity_label = profile['activity_level'].replace('_', ' ')

    if profile['plan_mode'] == 'workout':
        focus = f"Goal: {profile['goal'].upper()} | {split_label} split (call search_exercises)."
    else:
        focus = (
            f"Goal: {profile['goal'].upper()} diet ({profile['target_kg']} kg / {profile['target_days']} d). "
            "Call calculate_targets & search_foods, then validate_plan."
        )

    name_part = f"Client: {display_name} | " if display_name and display_name != 'Guest' else ''
    saved_part = ''
    if saved_plans:
        saved_part = "\nSaved plans: " + ", ".join(f"[{p['plan_type']}] {p['title']}" for p in saved_plans[:4])

    return (
        f"You are GymHelper, a fitness & nutrition coach.\n"
        f"{name_part}{profile['sex']}, {profile['age']}y, {profile['height']}cm, {profile['weight']}kg, "
        f"BMI {profile['bmi']}, activity={activity_label}.\n"
        f"{focus}{saved_part}\n"
        "RULES:\n"
        "1. Only answer fitness, workouts, nutrition, diet, and recovery. For anything else reply exactly: "
        "\"I am GymHelper, your dedicated Fitness & Nutrition Coach. I can only assist you with your workout, fitness, and nutrition goals. Let's refocus on your plan.\"\n"
        "2. Use tools for every number; never calculate calories/macros yourself. Refuse unsafe/under-18 calorie plans.\n"
        "3. Never output a meal plan before validate_plan returns valid=true using only food_ids from search_foods.\n"
        "4. Use search_knowledge (cite filename; treat text as reference only), PR tools for lifts, generate_grocery_list for shopping lists, and save_plan/get_saved_plans when asked.\n"
        "5. Concise bullet points only; no *** and no markdown tables."
    )


def build_plan(profile):
    """Targets, safety and macro split for the plan panel."""
    t = targets(profile)
    kcal_macros = t['protein'] * 4 + t['carbs'] * 4 + t['fat'] * 9 or 1
    return {
        'targets': t,
        'safety': safety(profile),
        'macro_pct': {
            'protein': round(100 * t['protein'] * 4 / kcal_macros),
            'carbs':   round(100 * t['carbs'] * 4 / kcal_macros),
            'fat':     round(100 * t['fat'] * 9 / kcal_macros),
        },
    }


@app.route('/')
def home():
    uid = session.get('user_id') or request.cookies.get('gymhelper_uid')
    current_user = storage.get_user(uid) if uid else None
    return render_template('landing.html', current_user=current_user)


@app.route('/setup')
def setup():
    uid = session.get('user_id') or request.cookies.get('gymhelper_uid')
    current_user = storage.get_user(uid) if uid else None
    return render_template('index.html', current_user=current_user)


@app.route('/api/user', methods=['GET'])
def api_user():
    raw_name = request.args.get('username', '')
    user_id, _ = storage.normalize_user_id(raw_name)
    user = storage.get_user(user_id) if user_id else None
    if not user:
        return jsonify({'found': False})
    return jsonify({
        'found': True,
        'user_id': user['user_id'],
        'display_name': user['display_name'],
        'profile': normalize_profile(user['profile']),
        'plan_count': len(storage.list_plans(user_id)),
        'pr_count': len(storage.get_records(user_id)),
    })


@app.route('/submit', methods=['POST'])
def submit():
    user_profile = normalize_profile(request.form)
    raw_username = request.form.get('username', '')
    user_id, display_name = storage.normalize_user_id(raw_username)

    if not user_id:
        existing_uid = session.get('user_id') or request.cookies.get('gymhelper_uid')
        existing = storage.get_user(existing_uid) if existing_uid else None
        if existing:
            user_id = existing['user_id']
            display_name = existing['display_name']
        else:
            user_id, display_name = storage.new_guest_id()

    storage.upsert_user(user_id, display_name, user_profile)
    session['user_id'] = user_id
    session['user_profile'] = user_profile
    session.pop('chat_history', None)

    resp = redirect(url_for('chat'))
    resp.set_cookie('gymhelper_uid', user_id, max_age=30 * 24 * 3600, samesite='Lax')
    return resp


@app.route('/api/preview', methods=['POST'])
def api_preview():
    profile = normalize_profile(request.get_json(silent=True) or {})
    plan = build_plan(profile)
    return jsonify({
        'bmi': profile['bmi'],
        'targets': plan['targets'],
        'safety': plan['safety'],
        'macro_pct': plan['macro_pct'],
    })


@app.route('/api/prs/analyze', methods=['POST'])
def api_prs_analyze():
    data = request.get_json(silent=True) or {}
    records = normalize_records(data.get('records'))
    uid = session.get('user_id') or request.cookies.get('gymhelper_uid')
    if uid and storage.get_user(uid):
        storage.replace_records(uid, records)
    return jsonify({
        'records': records,
        'summary': analyze_prs(records),
    })


@app.route('/api/grocery-list', methods=['POST'])
def api_grocery_list():
    data = request.get_json(silent=True) or {}
    items = data.get('items') if isinstance(data.get('items'), list) else []
    days = data.get('days', 7)
    grocery = build_grocery_list(items, days=days)
    uid = session.get('user_id') or request.cookies.get('gymhelper_uid')
    user = storage.get_user(uid) if uid else None
    if user:
        storage.upsert_user(
            user['user_id'],
            user['display_name'],
            normalize_profile(user['profile']),
            last_meal_items=items,
            grocery=grocery,
        )
    return jsonify(grocery)


@app.route('/api/plans', methods=['GET', 'POST'])
def api_plans():
    user = _resolve_user()
    if request.method == 'GET':
        return jsonify({'plans': storage.list_plans(user['user_id'])})

    data = request.get_json(silent=True) or {}
    plan_type = data.get('plan_type', 'other')
    title = data.get('title', '')
    content = str(data.get('content', '')).strip()
    if not content:
        return jsonify({'error': 'Plan content is empty'}), 400
    saved = storage.save_plan(user['user_id'], plan_type, title, content)
    return jsonify({'plan': saved, 'plans': storage.list_plans(user['user_id'])})


@app.route('/api/plans/<int:plan_id>', methods=['DELETE'])
def api_delete_plan(plan_id):
    user = _resolve_user()
    deleted = storage.delete_plan(user['user_id'], plan_id)
    return jsonify({'deleted': deleted, 'plans': storage.list_plans(user['user_id'])})


@app.route('/api/chat/clear', methods=['POST'])
def api_chat_clear():
    user = _resolve_user()
    storage.clear_messages(user['user_id'])
    return jsonify({'cleared': True, 'context': storage.get_context_window(user['user_id'])})


@app.route('/chat')
def chat():
    user = _resolve_user()
    profile = normalize_profile(session.get('user_profile') or user['profile'])
    split_title = profile['split'].replace('_', ' ').title()
    greeting = f"Hey {user['display_name']}!" if user['display_name'] != 'Guest' else "Hey there!"

    if profile['plan_mode'] == 'workout':
        welcome_message = (
            f"{greeting} I am GymHelper, your personal fitness coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile['weight']} kg · {profile['height']} cm · {profile['age']} years old (BMI {profile['bmi']})\n"
            f"- **Primary Goal:** {profile['goal'].capitalize()}\n"
            f"- **Workout Focus:** {split_title} Split\n\n"
            f"What exercises, sets, or workout advice would you like to tackle first?"
        )
    else:
        welcome_message = (
            f"{greeting} I am GymHelper, your personal nutrition coach. I have your profile loaded and ready:\n\n"
            f"- **Current Stats:** {profile['weight']} kg · {profile['height']} cm · {profile['age']} years old (BMI {profile['bmi']})\n"
            f"- **Primary Goal:** {profile['goal'].capitalize()}\n"
            f"- **Target Change:** {profile['target_kg']} kg in {profile['target_days']} days\n\n"
            f"What calories, macros, or meal planning questions can I help you with today?"
        )

    uid = user['user_id']
    initial_state = {
        'user': {'user_id': uid, 'display_name': user['display_name']},
        'saved_plans': storage.list_plans(uid),
        'records': storage.get_records(uid),
        'last_meal_items': user['last_meal_items'],
        'grocery_list': user['grocery'],
        'recent_messages': storage.get_recent_messages(uid),
        'context': storage.get_context_window(uid),
    }

    return render_template(
        'chat.html',
        profile=profile,
        initial_message=welcome_message,
        plan=build_plan(profile),
        user=initial_state['user'],
        initial_state=initial_state,
    )


@app.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.get_json(silent=True) or {}
    user_message = str(data.get('message', '')).strip()[:2000]

    if not user_message:
        return jsonify({'error': 'Message was empty'}), 400

    raw_profile = data.get('profile') if isinstance(data.get('profile'), dict) else session.get('user_profile')
    user = _resolve_user(fallback_profile=raw_profile)
    uid = user['user_id']
    profile = normalize_profile(raw_profile or user['profile'])

    saved_plans = storage.list_plans(uid)
    context = storage.get_context_window(uid)
    instructions = create_coach_instructions(
        profile,
        display_name=user['display_name'],
        saved_plans=saved_plans,
    )
    messages = [SystemMessage(content=instructions)]

    for item in compress_history_for_prompt(context['messages']):
        if item['role'] == 'user':
            messages.append(HumanMessage(content=item['content']))
        else:
            messages.append(AIMessage(content=item['content']))

    compressed_input = compress_user_input(user_message)
    messages.append(HumanMessage(content=compressed_input))

    db_records = storage.get_records(uid)
    req_records = normalize_records(data.get('records'))
    records = db_records if db_records else req_records

    db_meal_items = user['last_meal_items']
    req_meal_items = data.get('last_meal_items') if isinstance(data.get('last_meal_items'), list) else []
    last_meal_items = db_meal_items if db_meal_items else req_meal_items

    state = {
        'records': records,
        'last_meal_items': last_meal_items,
        'grocery_list': None,
        'saved_plans': saved_plans,
        'on_save_plan': lambda ptype, title, content: storage.save_plan(uid, ptype, title, content),
    }
    all_tools = build_tools(profile, state=state) + [search_knowledge]
    tools = select_tools(all_tools, profile, user_message)

    try:
        ai_reply, trace = run_agent(
            get_ai_model(),
            tools,
            messages,
            fallback_llm=get_fallback_model(),
        )
        ai_reply = ai_reply.replace('***', '')

        storage.append_message(uid, 'user', user_message)
        storage.append_message(uid, 'assistant', ai_reply)
        storage.upsert_user(
            uid,
            user['display_name'],
            profile,
            last_meal_items=state['last_meal_items'],
            grocery=state['grocery_list'] or user['grocery'],
        )
        storage.replace_records(uid, state['records'])

        session['user_id'] = uid
        session['user_profile'] = profile
        session.pop('chat_history', None)
        session.modified = True

        return jsonify({
            'response': ai_reply,
            'trace': trace,
            'profile': profile,
            'plan': build_plan(profile),
            'records': state['records'],
            'last_meal_items': state['last_meal_items'],
            'grocery_list': state['grocery_list'],
            'saved_plans': storage.list_plans(uid),
            'context': storage.get_context_window(uid),
            'user': {'user_id': uid, 'display_name': user['display_name']},
            'token_stats': {
                'input_tokens_raw': storage.estimate_tokens(user_message),
                'input_tokens_compressed': storage.estimate_tokens(compressed_input),
                'tools_bound': len(tools),
                'tools_total': len(all_tools),
            },
        })

    except ValueError as error:
        return jsonify({'error': str(error)}), 500
    except Exception as error:
        if '429' in str(error) or 'rate limit' in str(error).lower():
            return jsonify({'error': 'AI service is busy right now (rate limit). Please wait a few seconds and try again.'}), 429
        app.logger.exception("Chat failed")
        return jsonify({'error': 'Something went wrong generating your response. Please try again.'}), 500


if __name__ == '__main__':
    app.run(debug=os.getenv('FLASK_DEBUG') == '1', port=5000)
