import json
from datetime import date
from pathlib import Path

from langchain_core.tools import tool

DATA = Path(__file__).resolve().parent.parent / "data"
ACTIVITY = {
    "sedentary": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "active": 1.725,
    "very_active": 1.9,
}
CORE_FOOD_IDS = {
    "chicken_breast",
    "salmon",
    "eggs_whole",
    "greek_yogurt_0",
    "whey_protein",
    "white_rice",
    "oats_dry",
    "sweet_potato",
    "banana",
    "olive_oil",
    "peanut_butter",
    "broccoli",
}
CATEGORY_ORDER = ("protein", "dairy", "vegetables", "fruit", "grains", "fats", "other")


def load(name):
    """Load a JSON file from the data directory."""
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def targets(p):
    """Calculate Mifflin-St Jeor BMR, TDEE, daily calories, and macros."""
    bmr = 10 * p["weight"] + 6.25 * p["height"] - 5 * p["age"]
    bmr += 5 if p["sex"] == "male" else -161
    tdee = bmr * ACTIVITY.get(p.get("activity_level"), 1.55)

    # About 7700 kcal per kg is a standard planning estimate.
    if p.get("target_kg") and p.get("target_days"):
        delta = p["target_kg"] * 7700 / p["target_days"]
    else:
        delta = 400 if p["goal"] == "cut" else 250

    kcal = tdee - delta if p["goal"] == "cut" else tdee + delta
    protein = 1.8 * p["weight"]
    fat = 0.25 * kcal / 9
    carbs = max(0, (kcal - protein * 4 - fat * 9) / 4)
    return {
        "bmr": round(bmr),
        "tdee": round(tdee),
        "kcal": round(kcal),
        "protein": round(protein),
        "fat": round(fat),
        "carbs": round(carbs),
    }


def safety(p):
    """Check whether the user's age and weight-change target are safe."""
    problems = []
    if p["age"] < 18:
        problems.append("Under 18: no calorie targets. Refer to a doctor or dietitian.")
        return {"safe": False, "problems": problems}

    if p.get("target_kg") and p.get("target_days"):
        weekly = p["target_kg"] / p["target_days"] * 7
        limit = min(1.0, 0.01 * p["weight"]) if p["goal"] == "cut" else 0.5
        if weekly > limit:
            problems.append(
                f"{weekly:.2f} kg/week is above the {limit:.2f} kg/week limit."
            )

    t = targets(p)
    if t["kcal"] < t["bmr"]:
        problems.append("Calorie target is below BMR. Use a longer timeframe.")

    return {"safe": not problems, "problems": problems}


def estimate_1rm(weight_kg, reps):
    """Estimate 1-rep max using the Epley formula."""
    if reps <= 1:
        return round(float(weight_kg), 1)
    return round(float(weight_kg) * (1 + int(reps) / 30), 1)


def normalize_records(raw_records):
    """Validate and normalize a list of personal record entries (max 50)."""
    if not isinstance(raw_records, list):
        return []
    cleaned = []
    today = date.today().isoformat()
    for entry in raw_records[-50:]:
        if not isinstance(entry, dict):
            continue
        exercise = str(entry.get("exercise", "")).strip()[:60]
        if not exercise:
            continue
        try:
            weight_kg = float(entry.get("weight_kg"))
            reps = int(entry.get("reps", 1))
        except (TypeError, ValueError):
            continue
        if not (1.0 <= weight_kg <= 500.0) or not (1 <= reps <= 50):
            continue
        weight_kg = round(weight_kg, 1)
        log_date = str(entry.get("date") or today).strip()[:10] or today
        cleaned.append({
            "exercise": exercise,
            "weight_kg": weight_kg,
            "reps": reps,
            "date": log_date,
            "est_1rm": estimate_1rm(weight_kg, reps),
        })
    return cleaned


def _next_step_advice(exercise_key, latest, status):
    """Return a concise progression or plateau-breaking recommendation."""
    if status == "plateau":
        return "No gain across last 3 logs — take a 1-week deload (~85–90% weight) or vary rep range."
    if latest["reps"] < 8:
        return f"Target {latest['weight_kg']} kg x {latest['reps'] + 1} reps next session before adding load."
    step = 2.5 if any(k in exercise_key for k in ("bench", "squat", "deadlift", "row", "press")) else 1.5
    return f"Progress by +{step:g} kg ({round(latest['weight_kg'] + step, 1)} kg) next session."


def analyze_prs(records, exercise=None):
    """Group PR logs by exercise, compare against previous records, and detect plateaus."""
    cleaned = normalize_records(records)
    grouped = {}
    for rec in cleaned:
        key = rec["exercise"].strip().lower()
        grouped.setdefault(key, []).append(rec)

    filter_key = str(exercise).strip().lower() if exercise else ""
    lifts = []
    for key, entries in grouped.items():
        if filter_key and filter_key not in key:
            continue
        latest = entries[-1]
        previous = entries[-2] if len(entries) >= 2 else None
        best = max(entries, key=lambda r: (r["est_1rm"], r["weight_kg"]))

        if len(entries) == 1:
            status = "baseline"
        elif len(entries) >= 3 and max(r["est_1rm"] for r in entries[-3:]) <= entries[-3]["est_1rm"]:
            status = "plateau"
        elif latest["est_1rm"] > max(r["est_1rm"] for r in entries[:-1]):
            status = "new_pr"
        elif previous and latest["est_1rm"] > previous["est_1rm"]:
            status = "progressing"
        else:
            status = "below_best"

        lifts.append({
            "exercise": latest["exercise"],
            "count": len(entries),
            "best": best,
            "latest": latest,
            "previous": previous,
            "delta_kg": round(latest["weight_kg"] - previous["weight_kg"], 1) if previous else 0.0,
            "delta_1rm": round(latest["est_1rm"] - previous["est_1rm"], 1) if previous else 0.0,
            "status": status,
            "next_step": _next_step_advice(key, latest, status),
            "history": entries[-5:],
        })

    return {"lifts": lifts, "total_logs": len(cleaned)}


def format_qty(grams):
    """Format grams as g or kg for a shopping list."""
    if grams >= 1000:
        return f"{round(grams / 1000, 2):g} kg"
    return f"{round(grams)} g"


def build_grocery_list(items, days=7):
    """Combine duplicate meal items, scale by days, and group by food category."""
    try:
        days = int(days)
    except (TypeError, ValueError):
        days = 7
    days = max(1, min(30, days))

    foods = {f["id"]: f for f in load("foods.json")}
    combined = {}

    for item in items or []:
        if not isinstance(item, dict):
            continue
        grams = item.get("grams")
        if isinstance(grams, bool) or not isinstance(grams, (int, float)) or grams <= 0:
            continue

        food_id = str(item.get("food_id") or "").strip()
        food = foods.get(food_id)
        if food:
            key = food["id"]
            name = food["name"]
            category = food.get("category", "other")
        else:
            raw_name = str(item.get("name") or food_id).strip()
            if not raw_name:
                continue
            key = raw_name.lower()
            name = raw_name
            category = str(item.get("category") or "other").strip().lower()
            if category not in CATEGORY_ORDER:
                category = "other"

        if key not in combined:
            combined[key] = {
                "id": key,
                "name": name,
                "category": category,
                "daily_grams": 0.0,
            }
        combined[key]["daily_grams"] += float(grams)

    by_category = {cat: [] for cat in CATEGORY_ORDER}
    for entry in combined.values():
        daily = round(entry["daily_grams"], 1)
        total = round(daily * days, 1)
        cat = entry["category"] if entry["category"] in by_category else "other"
        by_category[cat].append({
            "id": entry["id"],
            "name": entry["name"],
            "category": cat,
            "daily_grams": daily,
            "total_grams": total,
            "display_qty": format_qty(total),
            "purchased": False,
        })

    categories = []
    total_items = 0
    for cat in CATEGORY_ORDER:
        rows = sorted(by_category[cat], key=lambda r: r["name"].lower())
        if rows:
            categories.append({"name": cat, "items": rows})
            total_items += len(rows)

    return {"days": days, "total_items": total_items, "categories": categories}


def _effective_profile(profile, target_kg=None, target_days=None, goal=None):
    """Copy profile and override only requested goal parameters, keeping stats locked."""
    eff = dict(profile)
    if target_kg is not None:
        eff["target_kg"] = target_kg
    if target_days is not None:
        eff["target_days"] = target_days
    if goal in ("bulk", "cut"):
        eff["goal"] = goal
    return eff


def build_tools(profile, state=None):
    """Build LangChain tools bound to the user's validated profile and request state."""
    if state is None:
        state = {
            "records": [],
            "last_meal_items": [],
            "grocery_list": None,
            "saved_plans": [],
            "on_save_plan": None,
        }
    state.setdefault("records", [])
    state.setdefault("last_meal_items", [])
    state.setdefault("grocery_list", None)
    state.setdefault("saved_plans", [])
    state.setdefault("on_save_plan", None)

    @tool
    def calculate_targets(
        target_kg: float | None = None,
        target_days: int | None = None,
        goal: str | None = None,
    ) -> dict:
        """Get the user's BMR, TDEE, daily calories and macros if the goal is safe."""
        eff = _effective_profile(profile, target_kg, target_days, goal)
        check = safety(eff)
        if not check["safe"]:
            return check
        return {"safe": True, **targets(eff)}

    @tool
    def check_goal_safety(
        target_kg: float | None = None,
        target_days: int | None = None,
        goal: str | None = None,
    ) -> dict:
        """Check whether the user's goal is safe. Call before any diet plan."""
        eff = _effective_profile(profile, target_kg, target_days, goal)
        return safety(eff)

    @tool
    def search_foods(query: str = "") -> str:
        """List foods as id:kcal/P/C/F per 100g. Leave query empty for 12 balanced staples."""
        foods = load("foods.json")
        q = query.strip().lower()
        selected = []
        if q:
            selected = [
                f for f in foods
                if q in f["name"].lower() or q in f["id"].lower()
            ][:12]
        if not selected:
            selected = [f for f in foods if f["id"] in CORE_FOOD_IDS]
        lines = ["id: kcal/P/C/F per 100g"]
        lines.extend(
            f"{f['id']}:{f['kcal']}/{f['protein']}/{f['carbs']}/{f['fat']}"
            for f in selected
        )
        return "\n".join(lines)

    @tool
    def search_exercises(split: str = "") -> list:
        """List exercises for a split: full_body, pull, push, legs or arms."""
        key = split.strip().lower().replace(" ", "_").replace("-", "_")
        if not key:
            key = profile.get("split", "full_body")
        return [e for e in load("exercises.json") if e["split"] == key][:12]

    @tool
    def validate_plan(items: list[dict]) -> dict:
        """Check one day of food. items: [{"food_id": str, "grams": number}]."""
        check = safety(profile)
        if not check["safe"]:
            return check

        foods = {f["id"]: f for f in load("foods.json")}
        total = dict.fromkeys(["kcal", "protein", "carbs", "fat"], 0.0)
        valid_items = []

        for item in items:
            if not isinstance(item, dict):
                return {"valid": False, "error": f"Bad item: {item}"}
            food = foods.get(item.get("food_id"))
            grams = item.get("grams")
            if (
                not food
                or isinstance(grams, bool)
                or not isinstance(grams, (int, float))
                or grams <= 0
            ):
                return {"valid": False, "error": f"Bad item: {item}"}
            valid_items.append({"food_id": food["id"], "grams": round(float(grams), 1)})
            for key in total:
                total[key] += food[key] * grams / 100

        state["last_meal_items"] = valid_items

        goal = targets(profile)
        issues = []
        if abs(total["kcal"] - goal["kcal"]) > 0.05 * goal["kcal"]:
            issues.append(
                f"Calories are {round(total['kcal'] - goal['kcal']):+d} kcal from target ({goal['kcal']})."
            )
        if total["protein"] < 0.9 * goal["protein"]:
            issues.append(
                f"Protein is {round(goal['protein'] - total['protein'])} g below target ({goal['protein']} g)."
            )

        return {
            "valid": not issues,
            "issues": issues,
            "target": goal,
            "total": {k: round(v) for k, v in total.items()},
        }

    @tool
    def update_profile(weight: float) -> dict:
        """Save a new body weight in kg when the user reports one."""
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 30 <= weight <= 300:
            return {"error": "Weight must be between 30 and 300 kg."}
        profile["weight"] = round(float(weight), 1)
        profile["bmi"] = round(profile["weight"] / (profile["height"] / 100) ** 2, 1)
        return {"updated": True, "weight": profile["weight"], "bmi": profile["bmi"]}

    @tool
    def log_personal_record(exercise: str, weight_kg: float, reps: int = 1) -> dict:
        """Log a lift performance (kg and reps), compare to prior best, and suggest next progression."""
        name = str(exercise or "").strip()[:60]
        if not name:
            return {"error": "Exercise name is required."}
        if isinstance(weight_kg, bool) or not isinstance(weight_kg, (int, float)) or not 1 <= weight_kg <= 500:
            return {"error": "Weight must be between 1 and 500 kg."}
        if isinstance(reps, bool) or not isinstance(reps, int) or not 1 <= reps <= 50:
            return {"error": "Reps must be between 1 and 50."}

        entry = {
            "exercise": name,
            "weight_kg": round(float(weight_kg), 1),
            "reps": int(reps),
            "date": date.today().isoformat(),
            "est_1rm": estimate_1rm(weight_kg, reps),
        }
        updated = normalize_records(state["records"] + [entry])
        state["records"] = updated
        summary = analyze_prs(updated, name)
        lift = summary["lifts"][0] if summary["lifts"] else None
        return {
            "logged": entry,
            "is_new_pr": bool(lift and lift["status"] == "new_pr"),
            "status": lift["status"] if lift else "baseline",
            "delta_kg": lift["delta_kg"] if lift else 0.0,
            "delta_1rm": lift["delta_1rm"] if lift else 0.0,
            "best": lift["best"] if lift else entry,
            "next_step": lift["next_step"] if lift else "",
        }

    @tool
    def review_personal_records(exercise: str = "") -> dict:
        """Analyze logged personal records for progress, plateaus, and next-step progressions."""
        return analyze_prs(state["records"], exercise or None)

    @tool
    def generate_grocery_list(days: int = 7, items: list[dict] | None = None) -> dict:
        """Convert meal plan items into a categorized grocery list scaled for N days."""
        source_items = items if items else state.get("last_meal_items")
        if not source_items:
            return {"error": "No meal plan items found yet. Draft and validate a meal plan first."}
        grocery = build_grocery_list(source_items, days=days)
        if grocery["total_items"] == 0:
            return {"error": "No valid food items found for grocery list."}
        state["grocery_list"] = grocery
        return grocery

    @tool
    def save_plan(plan_type: str, title: str, content: str) -> dict:
        """Save an important meal plan ('meal'), workout plan ('workout'), or note ('other') for this user."""
        clean_type = str(plan_type or "other").strip().lower()
        if clean_type not in ("meal", "workout", "other"):
            clean_type = "other"
        clean_title = str(title or f"Saved {clean_type} plan").strip()[:80]
        clean_content = str(content or "").strip()[:6000]
        if not clean_content:
            return {"error": "Plan content cannot be empty."}

        cb = state.get("on_save_plan")
        if callable(cb):
            saved = cb(clean_type, clean_title, clean_content)
        else:
            saved = {
                "id": len(state["saved_plans"]) + 1,
                "plan_type": clean_type,
                "title": clean_title,
                "content": clean_content,
                "created_at": date.today().isoformat(),
            }
        state["saved_plans"] = [saved] + [
            p for p in state["saved_plans"] if p.get("id") != saved.get("id")
        ]
        return {
            "saved": True,
            "id": saved["id"],
            "plan_type": saved["plan_type"],
            "title": saved["title"],
        }

    @tool
    def get_saved_plans(plan_type: str = "") -> list:
        """List this user's saved meal plans, workout plans, or notes."""
        filter_type = str(plan_type or "").strip().lower()
        plans = state.get("saved_plans", [])
        if filter_type in ("meal", "workout", "other"):
            plans = [p for p in plans if p.get("plan_type") == filter_type]
        return [
            {
                "id": p.get("id"),
                "plan_type": p.get("plan_type"),
                "title": p.get("title"),
                "created_at": p.get("created_at"),
                "content": str(p.get("content", ""))[:800],
            }
            for p in plans[:8]
        ]

    return [
        calculate_targets,
        check_goal_safety,
        search_foods,
        search_exercises,
        validate_plan,
        update_profile,
        log_personal_record,
        review_personal_records,
        generate_grocery_list,
        save_plan,
        get_saved_plans,
    ]
