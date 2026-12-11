import json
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


def build_tools(profile):
    """Build LangChain tools bound to the user's validated profile."""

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
            for key in total:
                total[key] += food[key] * grams / 100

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

    return [
        calculate_targets,
        check_goal_safety,
        search_foods,
        search_exercises,
        validate_plan,
        update_profile,
    ]

