import re

_GREETING_RE = re.compile(
    r"^(?:hey|hi|hello|yo)\s+(?:there|coach|gymhelper|assistant)?[,!.\s]*",
    re.I,
)
_REQUEST_FILLER_RE = re.compile(
    r"\b(?:could you please|can you please|would you please|i was wondering if you could|"
    r"please help me to|please help me|can you|could you|would you|i want you to|"
    r"i need you to|tell me|help me)\b",
    re.I,
)
_HEDGE_WORDS_RE = re.compile(
    r"\b(?:basically|actually|honestly|literally|kind of|sort of|just|really|very|please)\b",
    re.I,
)
_DUP_WORD_RE = re.compile(r"\b([a-z]+)\s+\1\b", re.I)

_DIET_KEYWORDS = (
    "diet", "meal", "food", "calor", "kcal", "macro", "protein", "carb",
    "fat", "eat", "cut", "bulk", "kg", "day", "grocer", "shop", "breakfast",
    "lunch", "dinner", "snack",
)
_GROCERY_KEYWORDS = ("grocer", "shop", "buy", "ingredient", "market", "list")
_WORKOUT_KEYWORDS = (
    "workout", "exercise", "split", "pull", "push", "leg", "arm", "full body",
    "gym", "train", "set", "rep", "form", "squat", "bench", "deadlift", "row", "press",
)
_PR_KEYWORDS = (
    "pr", "record", "personal best", "bench", "squat", "deadlift", "1rm",
    "lift", "plateau", "progress", "strength", "log",
)
_SAVED_KEYWORDS = ("save", "saved", "recall", "stored", "remember", "previous plan", "my plan")
_WEIGHT_KEYWORDS = ("weigh", "weight", "kg", "lost", "gained", "update")
_KNOWLEDGE_KEYWORDS = (
    "how", "why", "form", "tip", "recover", "sleep", "deload", "protein",
    "hydrat", "warm", "injur", "overload", "volume", "science", "explain", "what", "best",
)


def compress_user_input(text: str, max_chars: int = 600) -> str:
    """Compress user input deterministically while keeping numbers, units, and intent intact."""
    collapsed = re.sub(r"\s+", " ", str(text or "")).strip()
    collapsed = re.sub(r"([!?.,])\1+", r"\1", collapsed)
    collapsed = _DUP_WORD_RE.sub(r"\1", collapsed)
    if len(collapsed) <= 35:
        return collapsed[:max_chars]

    comp = _GREETING_RE.sub("", collapsed)
    comp = _REQUEST_FILLER_RE.sub("", comp)
    comp = _HEDGE_WORDS_RE.sub("", comp)
    comp = re.sub(r"\s+([,.;!?])", r"\1", comp)
    comp = re.sub(r"^[,.;:\s]+", "", comp)
    comp = re.sub(r"\s+", " ", comp).strip()

    if len(comp) < 4:
        comp = collapsed
    return comp[:max_chars]


def compress_history_message(role: str, content: str, keep_full: bool = False) -> str:
    """Strip markdown noise and trim older messages to save prompt tokens."""
    text = str(content or "").strip()
    text = re.sub(r"[#*_`]+", "", text)
    text = re.sub(r"\s*\n+\s*[-•]?\s*", "; ", text)
    text = re.sub(r"\s+", " ", text).strip(" ;")
    limit = 450 if keep_full else 200
    if len(text) > limit:
        text = text[: limit - 3].rstrip() + "..."
    return text


def compress_history_for_prompt(messages: list[dict]) -> list[dict]:
    """Keep the newest 2 turns detailed and aggressively compact earlier turns."""
    if not messages:
        return []
    cutoff = max(0, len(messages) - 2)
    out = []
    for idx, msg in enumerate(messages):
        compact = compress_history_message(
            msg.get("role", "user"),
            msg.get("content", ""),
            keep_full=(idx >= cutoff),
        )
        if compact:
            out.append({"role": msg["role"], "content": compact})
    return out


def select_tools(all_tools: list, profile: dict, user_message: str) -> list:
    """Bind only the tools relevant to the user's mode and message to cut schema tokens."""
    by_name = {t.name: t for t in all_tools}
    msg = str(user_message or "").lower()
    mode = (profile or {}).get("plan_mode", "workout")
    chosen = []

    def add(*names):
        for name in names:
            if name in by_name and by_name[name] not in chosen:
                chosen.append(by_name[name])

    if mode == "diet" or any(k in msg for k in _DIET_KEYWORDS):
        add("check_goal_safety", "calculate_targets", "search_foods", "validate_plan")

    if mode == "diet" or any(k in msg for k in _GROCERY_KEYWORDS):
        add("generate_grocery_list")

    if mode == "workout" or any(k in msg for k in _WORKOUT_KEYWORDS):
        add("search_exercises")

    if any(k in msg for k in _PR_KEYWORDS):
        add("log_personal_record", "review_personal_records")

    if any(k in msg for k in _SAVED_KEYWORDS):
        add("save_plan", "get_saved_plans")

    if any(k in msg for k in _WEIGHT_KEYWORDS):
        add("update_profile")

    if mode == "workout" or any(k in msg for k in _KNOWLEDGE_KEYWORDS):
        add("search_knowledge")

    if len(chosen) < 2:
        if mode == "diet":
            add("check_goal_safety", "calculate_targets", "search_foods", "validate_plan")
        else:
            add("search_exercises", "search_knowledge")

    return chosen
