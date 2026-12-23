from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote_plus
import json
import os
import re
import requests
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
        items_str = "; ".join(
            f"[{p['plan_type']}] {p['title']}: {str(p.get('content', ''))[:220]}"
            for p in saved_plans[:5]
        )
        saved_part = "\nSaved basket (workout & meal plans): " + items_str

    return (
        f"You are GymHelper, a fitness & nutrition coach.\n"
        f"{name_part}{profile['sex']}, {profile['age']}y, {profile['height']}cm, {profile['weight']}kg, "
        f"BMI {profile['bmi']}, activity={activity_label}.\n"
        f"{focus}{saved_part}\n"
        "RULES:\n"
        "1. Only answer fitness, workouts, nutrition, meal plans, food preferences, and recovery. "
        "Never refuse meal plan requests, food preferences, or short follow-ups like 'meal plan'. "
        "Only for clearly unrelated topics (e.g. cars, coding, politics), reply politely that you only help with fitness and nutrition.\n"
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


_IMAGE_CACHE = {}


def _pixabay_supp_queries(query):
    """Build accurate supplement-specific Pixabay queries from the AI's supplement name/query."""
    raw = re.sub(r'\([^)]*\)', ' ', str(query or '').lower()).strip()
    if 'creatine' in raw:
        return ['creatine supplement', 'creatine', 'white powder scoop']
    if 'whey' in raw or 'casein' in raw or 'protein' in raw:
        return ['whey protein', 'protein shake', 'protein powder']
    if 'omega' in raw or 'fish oil' in raw:
        return ['fish oil capsules', 'omega 3 capsules']
    if 'beta' in raw and 'alanine' in raw:
        return ['beta alanine', 'supplement capsules', 'fitness supplement']
    if 'citrulline' in raw or 'arginine' in raw or 'bcaa' in raw or 'amino' in raw:
        return ['amino acid supplement', 'supplement capsules', 'fitness supplement']
    if 'vitamin d' in raw:
        return ['vitamin d3', 'vitamin d capsules', 'vitamin pills']
    if 'magnesium' in raw or 'zinc' in raw or 'calcium' in raw or 'iron' in raw:
        word = next((w for w in ('magnesium', 'zinc', 'calcium', 'iron') if w in raw), 'mineral')
        return [f'{word} supplement', f'{word} pills', 'supplement capsules']
    if 'caffeine' in raw or 'pre-workout' in raw or 'pre workout' in raw:
        return ['pre workout', 'fitness supplement', 'protein shaker']

    words = [
        w for w in re.split(r'[^a-z0-9]+', raw)
        if len(w) >= 2 and w not in {'monohydrate', 'isolate', 'glycinate', 'malate', 'citrate', 'for', 'and', 'with'}
    ]
    candidates = []
    if len(words) >= 2:
        candidates.append(f"{words[0]} {words[1]}")
    if words:
        candidates.append(f"{words[0]} supplement")
    return [c for c in dict.fromkeys(candidates) if c][:3]


def _pixabay_hq_url(hit):
    """Return a crisp 640px Cloudflare CDN image URL from a Pixabay hit."""
    preview = hit.get('previewURL') or ''
    if preview:
        return re.sub(r'_150(\.\w+)$', r'_640\1', preview)
    return hit.get('webformatURL') or ''


def fetch_supplement_images(query, per_page=3):
    """Fetch supplement visuals and tags from Pixabay using PIXABAY_API_KEY."""
    api_key = (os.getenv('PIXABAY_API_KEY') or '').strip()
    if not api_key or not query:
        return []
    cache_key = ('supp_v2', query.lower().strip(), int(per_page))
    if cache_key in _IMAGE_CACHE:
        return _IMAGE_CACHE[cache_key]
    bad_tags = (
        'holi', 'festival', 'color powder', 'paint', 'beet', 'plant', 'garden',
        'orange', 'fruit', 'citrus', 'leaf', 'leaves', 'illustration', 'vector', 'cartoon',
    )
    candidates = _pixabay_supp_queries(query) + ['supplement capsules', 'protein shaker']
    api_per_page = max(3, min(200, int(per_page)))
    for q in candidates:
        try:
            resp = requests.get(
                'https://pixabay.com/api/',
                params={
                    'key': api_key,
                    'q': q,
                    'image_type': 'photo',
                    'order': 'popular',
                    'safesearch': 'true',
                    'per_page': max(6, api_per_page),
                },
                headers={'User-Agent': 'Mozilla/5.0'},
                timeout=2.5,
            )
            if resp.status_code in (429, 500, 502, 503):
                break
            if resp.status_code != 200:
                continue
            hits = resp.json().get('hits') or []
            filtered = [
                h for h in hits
                if _pixabay_hq_url(h)
                and not any(bt in str(h.get('tags', '')).lower() for bt in bad_tags)
            ]
            if filtered:
                result = [
                    {
                        'id': h.get('id'),
                        'preview': _pixabay_hq_url(h),
                        'url': _pixabay_hq_url(h),
                        'tags': h.get('tags', ''),
                        'page_url': h.get('pageURL', ''),
                    }
                    for h in filtered[:per_page]
                ]
                if len(_IMAGE_CACHE) > 200:
                    _IMAGE_CACHE.clear()
                _IMAGE_CACHE[cache_key] = result
                return result
        except Exception:
            continue
    return []


SUPPLEMENT_CATALOG = [
    ('creatine', 'Creatine Monohydrate', 'creatine powder scoop', 'Supports ATP regeneration, strength output, and lean muscle volume.', 'protein_group_none'),
    ('whey', 'Whey Protein', 'whey protein powder', 'Fast-digesting complete protein to help hit daily muscle-building protein targets.', 'protein_group'),
    ('casein', 'Casein Protein', 'protein shake glass', 'Slow-digesting dairy protein often used before sleep for overnight recovery.', 'protein_group'),
    ('plant protein', 'Plant Protein', 'vegan protein powder', 'Dairy-free protein blend (pea/rice) for muscle repair and daily protein intake.', 'protein_group'),
    ('protein', 'Protein Powder', 'protein powder shake', 'Convenient high-protein supplement to bridge daily protein gaps.', 'protein_group'),
    ('omega', 'Omega-3 Fish Oil', 'fish oil capsules', 'Provides EPA & DHA fatty acids for cardiovascular, joint, and recovery support.', None),
    ('fish oil', 'Omega-3 Fish Oil', 'fish oil capsules', 'Provides EPA & DHA fatty acids for cardiovascular, joint, and recovery support.', None),
    ('vitamin d', 'Vitamin D3', 'vitamin d capsules sunlight', 'Supports bone density, immune function, and hormonal health.', None),
    ('magnesium', 'Magnesium Glycinate', 'supplement pills bottle', 'Supports muscle relaxation, sleep quality, and nervous system recovery.', None),
    ('zinc', 'Zinc', 'zinc supplement tablets', 'Essential mineral for immune defense, protein synthesis, and recovery.', None),
    ('caffeine', 'Caffeine', 'coffee caffeine energy', 'Ergogenic stimulant that boosts alertness, focus, and training output.', None),
    ('pre-workout', 'Pre-Workout', 'fitness pre workout drink', 'Performance blend aimed at energy, blood flow, and training intensity.', None),
    ('preworkout', 'Pre-Workout', 'fitness pre workout drink', 'Performance blend aimed at energy, blood flow, and training intensity.', None),
    ('citrulline', 'L-Citrulline', 'pre workout drink fitness', 'Nitric oxide precursor that supports blood flow, pumps, and muscular endurance.', None),
    ('beta-alanine', 'Beta-Alanine', 'athlete sprint training', 'Buffers muscle acidity to delay fatigue during high-intensity sets.', None),
    ('electrolyte', 'Electrolytes', 'hydration sports drink', 'Replenishes sodium, potassium, and magnesium lost through sweat.', None),
    ('collagen', 'Collagen Peptides', 'collagen powder supplement', 'Supports tendon, ligament, and joint connective tissue health.', None),
    ('ashwagandha', 'Ashwagandha', 'herbal supplement capsules', 'Adaptogenic herb studied for stress management and recovery support.', None),
    ('multivitamin', 'Multivitamin', 'multivitamin tablets', 'Broad-spectrum micronutrient insurance for daily nutritional gaps.', None),
]


def build_supplement_cards(ai_reply, user_message='', limit=8):
    """Build one formatted row per suggested supplement with Pixabay image, description, and store link."""
    reply_lower = (ai_reply or '').lower()
    if (
        'what specific disease' in reply_lower
        or 'what exact disease' in reply_lower
        or 'i can only assist you with sports supplements' in reply_lower
    ):
        return []

    matches = []
    seen_names = set()
    seen_groups = set()

    for keyword, title, pixabay_query, summary, group in SUPPLEMENT_CATALOG:
        idx = reply_lower.find(keyword)
        if idx == -1:
            continue
        if title in seen_names:
            continue
        if group == 'protein_group' and 'protein_group' in seen_groups:
            continue
        seen_names.add(title)
        if group == 'protein_group':
            seen_groups.add('protein_group')
        matches.append((idx, title, pixabay_query, summary))

    matches.sort(key=lambda item: item[0])

    used_urls = set()
    cards = []
    for _, title, pixabay_query, summary in matches[:limit]:
        imgs = fetch_supplement_images(pixabay_query, per_page=4)
        chosen = None
        for img in imgs:
            url = img.get('url') or img.get('preview') or ''
            if url and url not in used_urls:
                chosen = img
                used_urls.add(url)
                break
        if not chosen and imgs:
            chosen = imgs[0]

        img_url = (chosen.get('url') or chosen.get('preview') or '') if chosen else ''
        cards.append({
            'name': title,
            'image_url': img_url,
            'description': summary,
            'tags': chosen.get('tags', '') if chosen else '',
            'store_url': f"https://www.iherb.com/search?kw={quote_plus(title)}",
            'store_label': 'Shop on iHerb',
        })

    return cards


def parse_supplements_json_reply(raw_reply, user_message=''):
    """Parse structured JSON from Dr. Supplements and attach a Pixabay image + store link to every supplement."""
    text = (raw_reply or '').strip()
    if not text:
        return "I couldn't generate a response right now. Please try asking about a specific supplement.", []

    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', text, flags=re.IGNORECASE).strip()
    match = re.search(r'\{[\s\S]*\}', cleaned)
    if match:
        try:
            payload = json.loads(match.group(0))
            if isinstance(payload, dict) and 'intro' in payload:
                intro = str(payload.get('intro') or '').strip()
                raw_items = payload.get('supplements')
                if not isinstance(raw_items, list):
                    raw_items = []

                parsed_items = []
                for item in raw_items[:8]:
                    if not isinstance(item, dict):
                        continue
                    name = str(item.get('name') or '').strip()
                    if not name:
                        continue
                    parsed_items.append({
                        'name': name,
                        'dosage': str(item.get('dosage') or '').strip(),
                        'description': str(item.get('description') or '').strip(),
                        'search_query': str(item.get('search_query') or name).strip(),
                    })

                queries = [p['search_query'] for p in parsed_items]
                with ThreadPoolExecutor(max_workers=6) as pool:
                    imgs_list = list(pool.map(lambda q: fetch_supplement_images(q, per_page=4), queries))

                used_urls = set()
                cards = []
                for p, imgs in zip(parsed_items, imgs_list):
                    chosen = None
                    for img in imgs:
                        url = img.get('preview') or img.get('url') or ''
                        if url and url not in used_urls:
                            chosen = img
                            used_urls.add(url)
                            break
                    if not chosen and imgs:
                        chosen = imgs[0]

                    img_url = (chosen.get('preview') or chosen.get('url') or '') if chosen else ''
                    cards.append({
                        'name': p['name'],
                        'dosage': p['dosage'],
                        'description': p['description'],
                        'image_url': img_url,
                        'store_url': f"https://www.iherb.com/search?kw={quote_plus(p['name'])}",
                        'store_label': 'Shop on iHerb',
                    })

                if not intro:
                    intro = "Here are your tailored supplement recommendations:" if cards else text
                return intro, cards
        except (ValueError, TypeError):
            pass

    return text, build_supplement_cards(text, user_message, limit=8)


def normalize_supplements_profile(raw):
    """Validate and normalize the Supplements Master intake form."""
    data = raw or {}
    valid_goals = ('muscle_gain', 'fat_loss', 'energy_endurance', 'health_recovery')
    valid_modes = ('performance', 'health')
    valid_focuses = (
        'protein_recovery', 'strength_power', 'pre_workout',
        'vitamins_minerals', 'joints_sleep', 'hydration_electrolytes',
    )
    valid_prefs = ('none', 'lactose_free', 'vegan', 'caffeine_free')

    supp_goal = str(data.get('supp_goal', 'muscle_gain')).strip().lower()
    if supp_goal not in valid_goals:
        supp_goal = 'muscle_gain'

    supp_mode = str(data.get('supp_mode', 'performance')).strip().lower()
    if supp_mode not in valid_modes:
        supp_mode = 'performance'

    supp_focus = str(data.get('supp_focus', 'protein_recovery')).strip().lower()
    if supp_focus not in valid_focuses:
        supp_focus = 'protein_recovery' if supp_mode == 'performance' else 'vitamins_minerals'

    has_condition = 'yes' if str(data.get('has_condition', 'no')).strip().lower() == 'yes' else 'no'

    dietary_pref = str(data.get('dietary_pref', 'none')).strip().lower()
    if dietary_pref not in valid_prefs:
        dietary_pref = 'none'

    return {
        'supp_goal': supp_goal,
        'supp_mode': supp_mode,
        'supp_focus': supp_focus,
        'has_condition': has_condition,
        'dietary_pref': dietary_pref,
    }


def create_supplements_instructions(profile, supp_profile=None):
    """System prompt restricting the AI to Dr. Supplements (Supplements Master)."""
    sp = supp_profile or normalize_supplements_profile({})
    activity_label = profile['activity_level'].replace('_', ' ')
    goal_label = sp['supp_goal'].replace('_', ' ').upper()
    focus_label = sp['supp_focus'].replace('_', ' ').upper()
    pref_label = sp['dietary_pref'].replace('_', ' ')

    safety_notes = []
    if profile['age'] < 18:
        safety_notes.append(
            "IMPORTANT: Client is under 18. Strongly advise consulting a pediatrician or doctor before any supplements, and strictly recommend against stimulants/pre-workouts."
        )
    if sp['has_condition'] == 'yes':
        safety_notes.append(
            "CRITICAL MEDICAL SAFETY RULE: The client indicated they ARE suffering from a medical condition or disease. "
            "If they have NOT yet stated their specific condition/disease in the conversation history, you MUST immediately ask them what exact disease or medical condition they have BEFORE recommending any supplements, so you do not suggest anything that could harm them."
        )
    if not safety_notes:
        safety_notes.append("Tailor evidence-based dosages (e.g., g/kg or mg/day) to their body weight and goal.")

    return f"""You are Dr. Supplements, the Supplements Master on GymHelper — an evidence-based sports supplement specialist and clinical nutritionist.
You are exclusively advising this client based on their InBody & Supplement Intake profile:
- Sex: {profile['sex']}
- Age: {profile['age']} years old
- Height: {profile['height']} cm
- Weight: {profile['weight']} kg
- BMI: {profile['bmi']}
- Activity Level: {activity_label}
- Supplement Goal: {goal_label}
- Supplement Focus: {sp['supp_mode'].upper()} -> {focus_label}
- Dietary Preference / Sensitivity: {pref_label}
- Reported Medical Condition / Disease: {sp['has_condition'].upper()}

{chr(10).join(safety_notes)}

STRICT RULES FOR DR. SUPPLEMENTS:
1. Your name is Dr. Supplements (Supplements Master).
2. Always interpret questions about physical performance, breathing/stamina, endurance, energy, fatigue, sleep, recovery, joints, or body composition in the context of gym training and sports supplementation—suggesting relevant, evidence-based supplements (e.g., L-Citrulline, Beta-Alanine, Electrolytes, Creatine Monohydrate, Whey Protein, Omega-3, Vitamin D3, Magnesium, Caffeine) tailored to their InBody stats. (If they mention a symptom like difficulty breathing, also add a brief note to consult a doctor if it's a medical issue.)
3. ONLY decline topics that are clearly unrelated to fitness, training, health, or supplements (such as cars, coding, politics, movies, or school homework). For clearly off-topic questions, politely say:
   "I am Dr. Supplements, your dedicated Supplements Master. I can only assist you with sports supplements, training performance support, dosages, and safety tailored to your InBody profile."
4. Clearly distinguish strong evidence from weak/unproven claims.
6. OUTPUT FORMAT: You MUST respond with valid JSON ONLY (no markdown fences, no extra text outside the JSON) using this exact structure:
{{
  "intro": "1-2 short sentences summarizing your advice (OR your medical condition question / off-topic refusal).",
  "supplements": [
    {{
      "name": "Exact Supplement Name (e.g. Creatine Monohydrate)",
      "dosage": "Exact dosage & timing tailored to their InBody weight/goal (e.g. 3-5g daily post-workout)",
      "description": "Clear 1-2 sentence explanation of benefits and why it fits this client.",
      "search_query": "2-3 word photo query (e.g. protein powder, fish oil capsules)"
    }}
  ]
}}
7. Never mention any supplement in "intro" unless it is in "supplements". If you are asking for their medical condition first or declining an off-topic question, set "supplements" to [].
8. Never use triple asterisks (***)."""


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

    target_url = url_for('chat', tab='grocery') if user_profile['plan_mode'] == 'diet' else url_for('chat')
    resp = redirect(target_url)
    resp.set_cookie('gymhelper_uid', user_id, samesite='Lax')
    return resp


@app.route('/api/session/reset', methods=['POST'])
def api_session_reset():
    """Start a completely fresh guest session when the user opens a new website session."""
    new_uid, new_display = storage.new_guest_id()
    profile = normalize_profile({})
    storage.upsert_user(new_uid, new_display, profile)
    session.clear()
    session['user_id'] = new_uid
    session['user_profile'] = profile
    session.modified = True
    resp = jsonify({'reset': True, 'user_id': new_uid})
    resp.set_cookie('gymhelper_uid', new_uid, samesite='Lax')
    return resp


@app.route('/api/preview', methods=['POST'])
def api_preview():
    profile = normalize_profile(request.get_json(silent=True) or {})
    session['user_profile'] = profile
    session.modified = True
    uid = session.get('user_id') or request.cookies.get('gymhelper_uid')
    user = storage.get_user(uid) if uid else None
    if user:
        storage.upsert_user(user['user_id'], user['display_name'], profile)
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
    if not items:
        return jsonify({'days': days, 'categories': [], 'empty': True})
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


def _is_error_plan_content(text):
    """Return True if text is empty or an AI error/rate-limit message rather than a real plan."""
    lower = str(text or '').strip().lower()
    if not lower:
        return True
    error_markers = (
        'ai service is busy',
        'rate limit',
        'connection error',
        'sorry, i could not answer',
        'missing groq_api_key',
        'something went wrong generating',
    )
    return any(m in lower for m in error_markers)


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
    if _is_error_plan_content(content):
        return jsonify({'error': 'Please generate a real plan with your GymHelper first.'}), 400
    if data.get('plan_id'):
        saved = storage.update_plan(user['user_id'], data.get('plan_id'), content, title=title or None)
        if not saved:
            saved = storage.save_plan(user['user_id'], plan_type, title, content)
    elif data.get('upsert'):
        saved = storage.upsert_plan_by_title(user['user_id'], plan_type, title, content)
    else:
        saved = storage.save_plan(user['user_id'], plan_type, title, content)
    return jsonify({'plan': saved, 'plans': storage.list_plans(user['user_id'])})


@app.route('/plans/<int:plan_id>')
def plan_detail(plan_id):
    user = _resolve_user()
    plan_item = storage.get_plan(user['user_id'], plan_id)
    if not plan_item:
        return redirect(url_for('chat', tab='saved'))

    sections = []
    for raw_line in str(plan_item.get('content', '')).splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if ':' in line and plan_item.get('plan_type') == 'meal':
            cat, rest = line.split(':', 1)
            raw_entries = [x.strip() for x in re.split(r'(?<=\))\s*,\s*', rest) if x.strip()]
            parsed_entries = []
            for entry in raw_entries:
                m = re.match(r'^(.*?)\s*\(([^()]+)\)\s*$', entry)
                if m:
                    parsed_entries.append({'name': m.group(1).strip(), 'qty': m.group(2).strip()})
                else:
                    parsed_entries.append({'name': entry, 'qty': ''})
            if parsed_entries:
                sections.append({'category': cat.strip(), 'entries': parsed_entries})
                continue
        sections.append({'category': None, 'entries': [{'name': line, 'qty': ''}]})

    return render_template(
        'plan_detail.html',
        plan_item=plan_item,
        sections=sections,
    )


@app.route('/api/plans/<int:plan_id>', methods=['DELETE'])
def api_delete_plan(plan_id):
    user = _resolve_user()
    deleted = storage.delete_plan(user['user_id'], plan_id)
    return jsonify({'deleted': deleted, 'plans': storage.list_plans(user['user_id'])})


@app.route('/api/chat/clear', methods=['POST'])
def api_chat_clear():
    user = _resolve_user()
    data = request.get_json(silent=True) or {}
    tab = str(data.get('tab', 'plan')).strip().lower()
    msg_uid = f"{user['user_id']}::meal" if tab == 'grocery' else user['user_id']
    storage.clear_messages(msg_uid)
    if tab == 'grocery':
        storage.upsert_user(
            user['user_id'],
            user['display_name'],
            normalize_profile(user['profile']),
            last_meal_items=[],
            grocery={},
        )
    return jsonify({'cleared': True, 'context': storage.get_context_window(msg_uid)})


@app.route('/chat')
def chat():
    user = _resolve_user()
    profile = normalize_profile(session.get('user_profile') or user['profile'])
    split_title = profile['split'].replace('_', ' ').title()
    greeting = f"Hey {user['display_name']}!" if user['display_name'] != 'Guest' else "Hey there!"

    workout_welcome = (
        f"{greeting} I am GymHelper, your personal workout coach. I have your profile loaded and ready:\n\n"
        f"- **Current Stats:** {profile['weight']} kg · {profile['height']} cm · {profile['age']} years old (BMI {profile['bmi']})\n"
        f"- **Primary Goal:** {profile['goal'].capitalize()}\n"
        f"- **Workout Focus:** {split_title} Split\n\n"
        f"What exercises, sets, or workout advice would you like to tackle first?"
    )
    target_kg = profile['target_kg'] or 4.0
    target_days = profile['target_days'] or 60
    meal_welcome = (
        f"{greeting} I am GymHelper, your gourmet nutrition coach. I have your profile loaded and ready:\n\n"
        f"- **Current Stats:** {profile['weight']} kg · {profile['height']} cm · {profile['age']} years old (BMI {profile['bmi']})\n"
        f"- **Primary Goal:** {profile['goal'].capitalize()}\n"
        f"- **Target Change:** {target_kg} kg in {target_days} days\n\n"
        f"What calories, macros, or meal planning questions can I help you with today?"
    )
    welcome_message = workout_welcome if profile['plan_mode'] == 'workout' else meal_welcome

    uid = user['user_id']
    meal_uid = f"{uid}::meal"
    edit_plan_id = request.args.get('edit_plan_id', type=int)
    editing_plan = storage.get_plan(uid, edit_plan_id) if edit_plan_id else None
    initial_state = {
        'user': {'user_id': uid, 'display_name': user['display_name']},
        'saved_plans': storage.list_plans(uid),
        'editing_plan': editing_plan,
        'records': storage.get_records(uid),
        'last_meal_items': user['last_meal_items'],
        'grocery_list': user['grocery'],
        'recent_messages': storage.get_recent_messages(uid),
        'recent_meal_messages': storage.get_recent_messages(meal_uid),
        'workout_welcome': workout_welcome,
        'meal_welcome': meal_welcome,
        'context': storage.get_context_window(meal_uid if profile['plan_mode'] == 'diet' else uid),
        'workout_context': storage.get_context_window(uid),
        'meal_context': storage.get_context_window(meal_uid),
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
    active_tab = str(data.get('active_tab', 'plan')).strip().lower()
    msg_uid = f"{uid}::meal" if active_tab == 'grocery' else uid
    context = storage.get_context_window(msg_uid)

    effective_profile = dict(profile)
    tab_note = ''
    tool_query = user_message
    if active_tab == 'grocery':
        effective_profile['plan_mode'] = 'diet'
        if not effective_profile.get('target_kg'):
            effective_profile['target_kg'] = 4.0
        if not effective_profile.get('target_days'):
            effective_profile['target_days'] = 60
        tool_query = f"meal diet grocery {user_message}"
        tab_note = (
            "\nACTIVE TAB: MEAL PLAN (Gourmet Nutritionist & Diet Coach). "
            "Focus strictly on creating a validated 1-day meal plan, daily calories, macros, and gourmet healthy meal ideas "
            "(call calculate_targets, search_foods, validate_plan). Do NOT give workout splits."
        )
    elif active_tab == 'prs':
        effective_profile['plan_mode'] = 'workout'
        tool_query = f"pr record lift {user_message}"
        tab_note = "\nACTIVE TAB: PRs (Workout & Strength Coach). Focus strictly on personal records, 1RM estimates, logging lifts, and strength progression."
    elif active_tab == 'saved':
        tool_query = f"saved plan {user_message}"
        tab_note = "\nACTIVE TAB: SAVED BASKET. Focus strictly on the user's Saved basket (both saved workout plans and saved meal plans listed above)."
    else:
        effective_profile['plan_mode'] = 'workout'
        tab_note = (
            f"\nACTIVE TAB: WORKOUT PLAN (Strength & Conditioning Coach). "
            f"Focus strictly on their {effective_profile['split'].replace('_', ' ').upper()} workout split, exercises, sets, reps, form, and recovery. "
            "Do NOT build meal plans here."
        )

    editing_plan_id = data.get('editing_plan_id')
    editing_plan = storage.get_plan(uid, editing_plan_id) if editing_plan_id else None
    editing_note = ''
    if editing_plan:
        editing_note = (
            f"\nUPDATING EXISTING SAVED {editing_plan['plan_type'].upper()} PLAN ({editing_plan['title']}):\n"
            f"{editing_plan['content']}\n"
            "Modify this existing plan according to the user's request and output the complete updated plan."
        )
    elif str(data.get('editing_plan_content') or '').strip():
        ep_title = str(data.get('editing_plan_title') or 'Meal Plan').strip()
        ep_content = str(data.get('editing_plan_content') or '').strip()
        editing_note = (
            f"\nUPDATING EXISTING SAVED PLAN ({ep_title}):\n"
            f"{ep_content}\n"
            "Modify this existing plan according to the user's request and output the complete updated plan."
        )

    instructions = create_coach_instructions(
        effective_profile,
        display_name=user['display_name'],
        saved_plans=saved_plans,
    ) + tab_note + editing_note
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
    all_tools = build_tools(effective_profile, state=state) + [search_knowledge]
    tools = select_tools(all_tools, effective_profile, tool_query)

    try:
        ai_reply, trace = run_agent(
            get_ai_model(),
            tools,
            messages,
            fallback_llm=get_fallback_model(),
        )
        ai_reply = ai_reply.replace('***', '')
        for key in ('weight', 'height', 'age', 'sex', 'activity_level', 'goal', 'target_kg', 'target_days', 'bmi'):
            if key in effective_profile:
                profile[key] = effective_profile[key]

        storage.append_message(msg_uid, 'user', user_message)
        storage.append_message(msg_uid, 'assistant', ai_reply)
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
            'context': storage.get_context_window(msg_uid),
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


@app.route('/supplements')
def supplements():
    profile = normalize_profile(session.get('user_profile'))
    supp_profile = normalize_supplements_profile(session.get('supplements_profile'))
    return render_template(
        'supplements.html',
        profile=profile,
        supp_profile=supp_profile,
        plan=build_plan(profile),
    )


@app.route('/supplements/submit', methods=['POST'])
def supplements_submit():
    profile = normalize_profile(request.form)
    supp_profile = normalize_supplements_profile(request.form)
    session['user_profile'] = profile
    session['supplements_profile'] = supp_profile
    session['supplements_history'] = []
    session.modified = True
    return redirect(url_for('supplements_chat'))


@app.route('/supplements/chat')
def supplements_chat():
    profile = normalize_profile(session.get('user_profile'))
    supp_profile = normalize_supplements_profile(session.get('supplements_profile'))
    goal_label = supp_profile['supp_goal'].replace('_', ' ').title()
    focus_label = supp_profile['supp_focus'].replace('_', ' ').title()

    if supp_profile['has_condition'] == 'yes':
        welcome_message = (
            f"Hello! I am **Dr. Supplements**, your **Supplements Master**. I have your InBody profile loaded "
            f"(**{profile['weight']} kg · {profile['height']} cm · {profile['age']} yo · BMI {profile['bmi']}**) "
            f"with a focus on **{goal_label}** ({focus_label}).\n\n"
            f"- **Important Safety Check:** You indicated that you are currently dealing with a medical condition or disease.\n"
            f"- **Before I suggest any supplements**, please tell me **what specific disease or medical condition you suffer from** (and any medications you take) so I can make sure I never recommend anything that could harm you."
        )
    else:
        welcome_message = (
            f"Hello! I am **Dr. Supplements**, your **Supplements Master**. I have your InBody & supplement profile loaded:\n\n"
            f"- **InBody Stats:** {profile['weight']} kg · {profile['height']} cm · {profile['age']} years old (BMI {profile['bmi']})\n"
            f"- **Supplement Goal:** {goal_label}\n"
            f"- **Focus Area:** {focus_label}\n\n"
            f"Ask me anything about supplements, dosages, timing, or stacks tailored to your body!"
        )

    return render_template(
        'supplements_chat.html',
        profile=profile,
        supp_profile=supp_profile,
        initial_message=welcome_message,
        plan=build_plan(profile),
    )


@app.route('/api/supplements/search')
def api_supplements_search():
    query = str(request.args.get('q', 'protein supplement')).strip()[:120]
    images = fetch_supplement_images(query, per_page=4)
    return jsonify({'query': query, 'images': images})


@app.route('/api/supplements/chat', methods=['POST'])
def api_supplements_chat():
    data = request.get_json(silent=True) or {}
    user_message = str(data.get('message', '')).strip()[:2000]

    if not user_message:
        return jsonify({'error': 'Message was empty'}), 400

    raw_profile = data.get('profile') if isinstance(data.get('profile'), dict) else session.get('user_profile')
    profile = normalize_profile(raw_profile)

    raw_supp = data.get('supp_profile') if isinstance(data.get('supp_profile'), dict) else session.get('supplements_profile')
    supp_profile = normalize_supplements_profile(raw_supp)

    instructions = create_supplements_instructions(profile, supp_profile)
    messages = [SystemMessage(content=instructions)]

    supp_history = trim_history(session.get('supplements_history', []))
    for item in supp_history:
        if item['role'] == 'user':
            messages.append(HumanMessage(content=item['content']))
        else:
            messages.append(AIMessage(content=item['content']))

    messages.append(HumanMessage(content=user_message))

    try:
        try:
            reply_msg = get_ai_model().invoke(messages)
        except Exception as err:
            fallback = get_fallback_model()
            if fallback is not None and ('429' in str(err) or 'rate limit' in str(err).lower()):
                reply_msg = fallback.invoke(messages)
            else:
                raise

        raw_reply = (reply_msg.content or '').strip().replace('***', '')
        intro_text, cards = parse_supplements_json_reply(raw_reply, user_message)
        intro_text = str(intro_text or '').replace('***', '')

        summary_names = ', '.join(c['name'] for c in cards)
        history_assistant = intro_text if not summary_names else f"{intro_text} (Suggested: {summary_names})"

        supp_history.append({'role': 'user', 'content': user_message})
        supp_history.append({'role': 'assistant', 'content': history_assistant})
        session['user_profile'] = profile
        session['supplements_profile'] = supp_profile
        session['supplements_history'] = trim_history(supp_history)
        session.modified = True

        return jsonify({
            'response': intro_text,
            'cards': cards,
            'profile': profile,
            'supp_profile': supp_profile,
            'plan': build_plan(profile),
        })

    except ValueError as error:
        return jsonify({'error': str(error)}), 500
    except Exception as error:
        if '429' in str(error) or 'rate limit' in str(error).lower():
            return jsonify({'error': 'AI service is busy right now (rate limit). Please wait a few seconds and try again.'}), 429
        app.logger.exception("Supplements chat failed")
        return jsonify({'error': 'Something went wrong generating your response. Please try again.'}), 500


def _fetch_mealdb_image(query, used_urls=None):
    """Fallback food photo lookup via TheMealDB (free, no key, reliable CDN)."""
    used = used_urls if isinstance(used_urls, set) else set()
    words = [w for w in re.split(r'[^a-zA-Z]+', str(query or '').lower()) if len(w) >= 3]
    stop = {'with', 'and', 'bowl', 'plate', 'healthy', 'gourmet', 'spicy', 'garlic', 'lemon', 'herb'}
    terms = [w for w in words if w not in stop] or words[:1] or ['chicken']
    for term in terms[:2] + ['chicken']:
        cache_key = ('mealdb', term)
        try:
            if cache_key in _IMAGE_CACHE:
                urls = _IMAGE_CACHE[cache_key]
            else:
                resp = requests.get(
                    'https://www.themealdb.com/api/json/v1/1/search.php',
                    params={'s': term},
                    timeout=2.5,
                )
                if resp.status_code != 200:
                    continue
                meals = resp.json().get('meals') or []
                urls = [m.get('strMealThumb') for m in meals if m.get('strMealThumb')]
                _IMAGE_CACHE[cache_key] = urls
            for u in urls:
                if u not in used:
                    used.add(u)
                    return u
            if urls:
                return urls[0]
        except Exception:
            continue
    return ''


def _pixabay_food_queries(query):
    """Build concise food-specific queries so Pixabay returns real matching dishes."""
    stop = {
        'with', 'and', 'bowl', 'power', 'plate', 'healthy', 'gourmet', 'fitness',
        'spicy', 'garlic', 'lemon', 'herb', 'protein', 'packed', 'loaded', 'style',
        'scramble', 'skillet', 'medley', 'roasted', 'baked', 'grilled', 'creamy',
        'sweet', 'fresh', 'simple', 'easy', 'quick',
    }
    words = [w for w in re.split(r'[^a-zA-Z]+', str(query or '').lower()) if len(w) >= 3 and w not in stop]
    queries = []
    if len(words) >= 2:
        queries.append(f"{words[0]} {words[1]}")
    if words:
        queries.append(f"{words[0]} food")
    if len(words) >= 2:
        queries.append(f"{words[1]} food")
    return [q for q in dict.fromkeys(queries) if q][:3] or ['healthy food']


def _fetch_food_image_candidates(query):
    """Return a list of matching dish photo URLs from Pixabay (and MealDB fallback)."""
    if not query:
        return []
    urls = []
    bad_tags = ('typography', 'abstract', 'background', 'easter', 'new year', 'party', 'illustration', 'vector')
    api_key = (os.getenv('PIXABAY_API_KEY') or '').strip()
    if api_key:
        for q in _pixabay_food_queries(query):
            cache_key = ('food_px_list', q)
            try:
                if cache_key in _IMAGE_CACHE:
                    found = _IMAGE_CACHE[cache_key]
                else:
                    resp = requests.get(
                        'https://pixabay.com/api/',
                        params={
                            'key': api_key,
                            'q': q,
                            'image_type': 'photo',
                            'category': 'food',
                            'order': 'popular',
                            'safesearch': 'true',
                            'per_page': 6,
                        },
                        headers={'User-Agent': 'Mozilla/5.0'},
                        timeout=2.5,
                    )
                    if resp.status_code in (429, 500, 502, 503):
                        break
                    if resp.status_code != 200:
                        continue
                    hits = resp.json().get('hits') or []
                    found = [
                        _pixabay_hq_url(h)
                        for h in hits
                        if _pixabay_hq_url(h)
                        and not any(bt in str(h.get('tags', '')).lower() for bt in bad_tags)
                    ]
                    _IMAGE_CACHE[cache_key] = found
                for u in found:
                    if u and u not in urls:
                        urls.append(u)
                if urls:
                    break
            except Exception:
                continue
    if not urls:
        fallback = _fetch_mealdb_image(query, set())
        if fallback:
            urls.append(fallback)
    return urls


def fetch_food_image(query, used_urls=None):
    """Fetch a matching food dish photo from Pixabay with MealDB fallback."""
    used = used_urls if isinstance(used_urls, set) else set()
    urls = _fetch_food_image_candidates(query)
    for url in urls:
        if url and url not in used:
            used.add(url)
            return url
    return urls[0] if urls else ''


def create_chef_instructions(profile):
    """System prompt restricting the AI to a Gourmet Chef & Nutritionist."""
    return f"""You are Chef GymHelper, a Michelin-trained Gourmet Chef and Certified Sports Nutritionist.
Client Profile:
- Sex: {profile['sex']}, Age: {profile['age']}, Height: {profile['height']} cm, Weight: {profile['weight']} kg (BMI {profile['bmi']})
- Goal: {profile['goal'].upper()}

STRICT RULES:
1. You are strictly a Gourmet Chef who specializes in high-nutrition, macro-friendly fitness cooking.
2. Never discuss anything outside cooking, recipes, ingredients, prep techniques, and nutrition.
3. All recipes must be practical, delicious, appetizing, and macro-balanced for the client's {profile['goal']} goal.
4. Always respond with valid JSON ONLY (no markdown fences, no extra text)."""


def _parse_json_object(raw_text):
    """Extract and parse the first JSON object from an LLM response."""
    cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', (raw_text or '').strip(), flags=re.IGNORECASE).strip()
    start = cleaned.find('{')
    if start == -1:
        raise ValueError("Chef did not return JSON")
    obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
    if not isinstance(obj, dict):
        raise ValueError("Chef did not return JSON")
    return obj


def _invoke_chef_json(messages):
    """Call LLM and extract parsed JSON object, retrying once if needed."""
    def _call(model, msgs):
        reply_msg = model.invoke(msgs)
        return _parse_json_object(getattr(reply_msg, 'content', '') or '')

    primary = get_ai_model()
    try:
        return _call(primary, messages)
    except Exception as err:
        fallback = get_fallback_model()
        if fallback is not None and ('429' in str(err) or 'rate limit' in str(err).lower()):
            return _call(fallback, messages)
        # Retry once with an explicit JSON-only reminder if the model returned prose/bad JSON
        retry_msgs = list(messages) + [
            HumanMessage(content="Return ONLY a valid raw JSON object matching the requested schema. No markdown, no extra text.")
        ]
        try:
            return _call(fallback if fallback is not None else primary, retry_msgs)
        except Exception:
            raise err


@app.route('/recipes')
def recipes():
    user = _resolve_user()
    profile = normalize_profile(session.get('user_profile') or user['profile'])
    saved_meal_plans = [p for p in storage.list_plans(user['user_id']) if p.get('plan_type') == 'meal']
    has_meal_plan = bool(saved_meal_plans)
    return render_template(
        'recipes.html',
        profile=profile,
        has_meal_plan=has_meal_plan,
        saved_meal_plans=saved_meal_plans,
        plan=build_plan(profile),
    )


@app.route('/api/recipes/suggest', methods=['POST'])
def api_recipes_suggest():
    user = _resolve_user()
    profile = normalize_profile(session.get('user_profile') or user['profile'])
    data = request.get_json(silent=True) or {}
    mode = str(data.get('mode', 'home')).strip().lower()
    ingredients = data.get('ingredients') if isinstance(data.get('ingredients'), list) else []
    ingredients = [str(i).strip()[:60] for i in ingredients if str(i).strip()][:20]
    selected_plan_id = data.get('plan_id')

    grocery = user.get('grocery') or {}
    meal_items = user.get('last_meal_items') or []
    saved_meal_plans = [p for p in storage.list_plans(user['user_id']) if p.get('plan_type') == 'meal']
    has_grocery = isinstance(grocery, dict) and bool(grocery.get('categories'))
    has_meal_plan = bool(saved_meal_plans)

    if mode == 'plan':
        client_plan_content = str(data.get('plan_content') or '').strip()
        client_plan_title = str(data.get('plan_title') or 'Meal Plan').strip()
        has_meal_plan = bool(saved_meal_plans or client_plan_content)
        if not has_meal_plan:
            return jsonify({'has_plan': False, 'recipes': []})
        chosen_plan = None
        if saved_meal_plans:
            chosen_plan = saved_meal_plans[0]
            if selected_plan_id is not None:
                for sp in saved_meal_plans:
                    if str(sp.get('id')) == str(selected_plan_id):
                        chosen_plan = sp
                        break
        if chosen_plan:
            chosen_title = chosen_plan.get('title', 'Meal Plan')
            chosen_content = chosen_plan.get('content', '')
        else:
            chosen_title = client_plan_title
            chosen_content = client_plan_content
        if _is_error_plan_content(chosen_content):
            return jsonify({
                'has_plan': False,
                'invalid_plan': True,
                'error': 'This saved plan does not contain any foods yet. Please generate a real meal plan with your Coach first.',
                'recipes': [],
            })
        plan_context = f"Saved meal plan ({chosen_title}): {chosen_content[:900]}"
        if selected_plan_id is None and has_grocery:
            grocery_names = []
            for cat in grocery.get('categories', []):
                for item in cat.get('items', []):
                    if item.get('name'):
                        grocery_names.append(f"{item['name']} ({item.get('display_qty', '')})")
            if grocery_names:
                plan_context += f" | Grocery items: {', '.join(grocery_names)}"
        elif selected_plan_id is None and meal_items:
            plan_context += f" | Meal items: {json.dumps(meal_items)}"
        user_prompt = (
            f"Create 3 to 6 distinct gourmet, macro-friendly recipes (minimum 3, maximum 6) based strictly on this user's active Meal Plan: {plan_context}\n"
            f"Return JSON with key 'recipes' containing between 3 and 6 objects, each with: "
            f"title, goal_tag ('{profile['goal'].capitalize()}'), prep_time (e.g. '20 min'), "
            f"kcal (integer), protein (integer), carbs (integer), image_query (3-4 words describing the dish photo), "
            f"ingredients_hint (short comma-separated list of key ingredients)."
        )
    else:
        if not ingredients:
            return jsonify({'has_plan': has_meal_plan, 'recipes': []})
        ing_list = ', '.join(ingredients)
        user_prompt = (
            f"The user has these ingredients at home: {ing_list}.\n"
            f"Create 3 to 6 distinct, appetizing gourmet fitness recipes (minimum 3, maximum 6) using primarily these ingredients (plus basic pantry seasonings). "
            f"Return JSON with key 'recipes' containing between 3 and 6 objects, each with: "
            f"title, goal_tag ('{profile['goal'].capitalize()}'), prep_time (e.g. '20 min'), "
            f"kcal (integer), protein (integer), carbs (integer), image_query (3-4 words describing the exact dish photo, e.g. 'pasta meatballs' or 'garlic chicken rice bowl'), "
            f"ingredients_hint (short comma-separated list of key ingredients)."
        )

    messages = [
        SystemMessage(content=create_chef_instructions(profile)),
        HumanMessage(content=user_prompt),
    ]

    try:
        payload = _invoke_chef_json(messages)
        raw_recipes = payload.get('recipes') or []
        parsed_recipes = []
        for idx, r in enumerate(raw_recipes[:6]):
            if not isinstance(r, dict):
                continue
            title = str(r.get('title') or f'Gourmet Fitness Dish {idx + 1}').strip()
            img_query = str(r.get('image_query') or title).strip()
            parsed_recipes.append({
                'id': idx + 1,
                'title': title,
                'goal_tag': str(r.get('goal_tag') or profile['goal'].capitalize()),
                'prep_time': str(r.get('prep_time') or '20 min'),
                'kcal': int(r.get('kcal') or 450),
                'protein': int(r.get('protein') or 35),
                'carbs': int(r.get('carbs') or 45),
                'image_query': img_query,
                'ingredients_hint': str(r.get('ingredients_hint') or ''),
            })

        with ThreadPoolExecutor(max_workers=6) as pool:
            candidate_lists = list(pool.map(lambda p: _fetch_food_image_candidates(p['title'] + ' ' + p['image_query']), parsed_recipes))

        used_urls = set()
        cards = []
        for p, candidates in zip(parsed_recipes, candidate_lists):
            chosen = ''
            for u in candidates:
                if u and u not in used_urls:
                    chosen = u
                    used_urls.add(u)
                    break
            if not chosen and candidates:
                chosen = candidates[0]
            p['image_url'] = chosen
            cards.append(p)
        session['last_recipes'] = cards
        session.modified = True
        return jsonify({'has_plan': has_meal_plan, 'recipes': cards})
    except ValueError as error:
        return jsonify({'error': str(error)}), 500
    except Exception as error:
        if '429' in str(error) or 'rate limit' in str(error).lower():
            return jsonify({'error': 'AI Chef is busy right now (rate limit). Please wait a few seconds and try again.'}), 429
        app.logger.exception("Recipes suggest failed")
        return jsonify({'error': 'Could not generate recipes right now. Please try again.'}), 500


@app.route('/recipes/detail', methods=['GET', 'POST'])
def recipe_detail():
    user = _resolve_user()
    profile = normalize_profile(session.get('user_profile') or user['profile'])

    if request.method == 'POST':
        recipe_meta = {
            'title': str(request.form.get('title') or 'Gourmet Fitness Bowl').strip(),
            'goal_tag': str(request.form.get('goal_tag') or profile['goal'].capitalize()).strip(),
            'prep_time': str(request.form.get('prep_time') or '20 min').strip(),
            'kcal': request.form.get('kcal', default=450, type=int),
            'protein': request.form.get('protein', default=35, type=int),
            'carbs': request.form.get('carbs', default=45, type=int),
            'image_url': str(request.form.get('image_url') or '').strip(),
            'ingredients_hint': str(request.form.get('ingredients_hint') or '').strip(),
        }
        session['active_recipe_meta'] = recipe_meta
        session.modified = True
    else:
        recipe_meta = session.get('active_recipe_meta')
        if not recipe_meta:
            return redirect(url_for('recipes'))

    prompt = (
        f"Generate the full gourmet recipe for '{recipe_meta['title']}' "
        f"(Target macros: ~{recipe_meta['kcal']} kcal, {recipe_meta['protein']}g protein, {recipe_meta['carbs']}g carbs; "
        f"prep time: {recipe_meta['prep_time']}; key ingredients: {recipe_meta['ingredients_hint']}).\n"
        f"Return JSON ONLY with:\n"
        f"- 'ingredients': list of 6-8 clear ingredient strings with exact amounts (e.g. '200g boneless chicken breast')\n"
        f"- 'steps': list of 4-5 step objects, each with 'step_title' (short 2-4 words like 'Season the chicken') and 'instruction' (clear 1-2 sentence culinary instruction)."
    )
    messages = [
        SystemMessage(content=create_chef_instructions(profile)),
        HumanMessage(content=prompt),
    ]

    ingredients = []
    steps = []
    try:
        detail = _invoke_chef_json(messages)
        ingredients = [str(x).strip() for x in (detail.get('ingredients') or []) if str(x).strip()][:10]
        for s in (detail.get('steps') or [])[:6]:
            if isinstance(s, dict) and s.get('instruction'):
                steps.append({
                    'step_title': str(s.get('step_title') or 'Step').strip(),
                    'instruction': str(s.get('instruction') or '').strip(),
                })
    except Exception:
        ingredients = [x.strip() for x in recipe_meta['ingredients_hint'].split(',') if x.strip()] or [
            '200g lean protein source', '150g complex carbohydrate', '1 cup fresh greens', '1 tsp olive oil', 'Sea salt & black pepper'
        ]
        steps = [
            {'step_title': 'Prep ingredients', 'instruction': 'Wash, chop, and measure all ingredients for quick cooking.'},
            {'step_title': 'Cook protein', 'instruction': 'Season evenly and sear over medium-high heat until cooked through.'},
            {'step_title': 'Combine & serve', 'instruction': 'Plate with your warm base and fresh greens, then serve immediately.'},
        ]

    return render_template(
        'recipe_detail.html',
        recipe=recipe_meta,
        ingredients=ingredients,
        steps=steps,
    )


if __name__ == '__main__':
    app.run(debug=os.getenv('FLASK_DEBUG') == '1', port=5000)
