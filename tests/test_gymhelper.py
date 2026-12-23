import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

import app as gym_app
import storage
from agent import rag
from agent.compression import (
    compress_history_for_prompt,
    compress_user_input,
    select_tools,
)
from agent.loop import run_agent
from agent.tools import (
    analyze_prs,
    build_grocery_list,
    build_tools,
    estimate_1rm,
    safety,
    targets,
)


def _base_profile(**overrides):
    profile = {
        "weight": 75.0,
        "height": 178.0,
        "age": 25,
        "sex": "male",
        "activity_level": "moderate",
        "goal": "cut",
        "plan_mode": "diet",
        "split": "full_body",
        "target_kg": 4.0,
        "target_days": 60,
        "bmi": 23.7,
    }
    profile.update(overrides)
    return profile


class TestAgentTools(unittest.TestCase):
    def test_targets_male_female_and_activity(self):
        male = _base_profile(goal="bulk", target_kg=None, target_days=None, activity_level="moderate")
        t_male = targets(male)
        # BMR = 10*75 + 6.25*178 - 5*25 + 5 = 1742.5 -> 1742; TDEE = 1742.5 * 1.55 = 2700.875
        self.assertEqual(t_male["bmr"], 1742)
        self.assertEqual(t_male["tdee"], 2701)
        self.assertEqual(t_male["kcal"], 2951)
        self.assertEqual(t_male["protein"], 135)

        female = _base_profile(sex="female", goal="cut", target_kg=None, target_days=None, activity_level="sedentary")
        t_female = targets(female)
        self.assertLess(t_female["bmr"], t_male["bmr"])
        self.assertLess(t_female["kcal"], t_female["tdee"])

    def test_safety_under_18(self):
        teen = _base_profile(age=16)
        check = safety(teen)
        self.assertFalse(check["safe"])
        self.assertTrue(any("Under 18" in msg for msg in check["problems"]))

        tools = {t.name: t for t in build_tools(teen)}
        calc_res = tools["calculate_targets"].invoke({})
        self.assertFalse(calc_res["safe"])
        val_res = tools["validate_plan"].invoke({"items": [{"food_id": "chicken_breast", "grams": 200}]})
        self.assertFalse(val_res["safe"])

    def test_safety_lose_10kg_in_14_days(self):
        unsafe = _base_profile(goal="cut", target_kg=10.0, target_days=14)
        check = safety(unsafe)
        self.assertFalse(check["safe"])
        self.assertTrue(any("limit" in msg for msg in check["problems"]))
        self.assertTrue(any("BMR" in msg for msg in check["problems"]))

        # Even if stored profile is safe, asking about 10 kg in 14 days via tool args is blocked.
        safe_prof = _base_profile(goal="cut", target_kg=2.0, target_days=60)
        tools = {t.name: t for t in build_tools(safe_prof)}
        check_override = tools["check_goal_safety"].invoke({"target_kg": 10.0, "target_days": 14, "goal": "cut"})
        self.assertFalse(check_override["safe"])

    def test_safety_valid_goal(self):
        prof = _base_profile(goal="cut", target_kg=4.0, target_days=60)
        check = safety(prof)
        self.assertTrue(check["safe"])
        self.assertEqual(check["problems"], [])

    def test_search_exercises_includes_full_body(self):
        tools = {t.name: t for t in build_tools(_base_profile(split="full_body"))}
        for split_query in ("full_body", "full body", "pull", "push", "legs", "arms"):
            res = tools["search_exercises"].invoke({"split": split_query})
            self.assertGreaterEqual(len(res), 5, f"Expected exercises for {split_query}")

    def test_search_foods_returns_all_and_unmatched_fallback(self):
        tools = {t.name: t for t in build_tools(_base_profile())}
        core = tools["search_foods"].invoke({"query": ""})
        self.assertIsInstance(core, str)
        lines = core.splitlines()
        self.assertEqual(len(lines), 13)  # header + 12 core staples
        self.assertIn("white_rice:", core)
        self.assertIn("olive_oil:", core)
        self.assertIn("chicken_breast:", core)
        self.assertIn("broccoli:", core)

        # Specific match finds items from full 30-food catalog
        turkey = tools["search_foods"].invoke({"query": "turkey"})
        self.assertIn("turkey_breast:", turkey)

        # Unmatched query falls back to the 12 core staples
        fallback = tools["search_foods"].invoke({"query": "oatmeal"})
        self.assertEqual(len(fallback.splitlines()), 13)
        self.assertIn("oats_dry:", fallback)

    def test_validate_plan_pass_and_fail(self):
        prof = _base_profile(goal="cut", target_kg=4.0, target_days=60)
        goal = targets(prof)
        tools = {t.name: t for t in build_tools(prof)}

        # Build a valid day close to goal['kcal'] (~2187 kcal) and >= 121.5g protein.
        valid_items = [
            {"food_id": "chicken_breast", "grams": 350},   # 577.5 kcal, 108.5g P
            {"food_id": "white_rice", "grams": 600},       # 780 kcal, 16.2g P
            {"food_id": "oats_dry", "grams": 150},         # 583.5 kcal, 25.35g P
            {"food_id": "olive_oil", "grams": 28},         # 247.5 kcal, 0g P
        ]
        res_ok = tools["validate_plan"].invoke({"items": valid_items})
        self.assertTrue(res_ok["valid"], f"Unexpected issues: {res_ok}")
        self.assertEqual(res_ok["target"]["kcal"], goal["kcal"])

        # Low protein & wrong calories
        res_fail = tools["validate_plan"].invoke({"items": [{"food_id": "white_rice", "grams": 200}]})
        self.assertFalse(res_fail["valid"])
        self.assertEqual(len(res_fail["issues"]), 2)

        # Invalid food / negative grams
        res_bad = tools["validate_plan"].invoke({"items": [{"food_id": "unknown_food", "grams": 100}]})
        self.assertFalse(res_bad["valid"])
        self.assertIn("error", res_bad)

        res_neg = tools["validate_plan"].invoke({"items": [{"food_id": "chicken_breast", "grams": -10}]})
        self.assertFalse(res_neg["valid"])
        self.assertIn("error", res_neg)

    def test_update_profile(self):
        prof = _base_profile(weight=75.0, height=178.0)
        tools = {t.name: t for t in build_tools(prof)}
        res = tools["update_profile"].invoke({"weight": 80.0})
        self.assertTrue(res["updated"])
        self.assertEqual(prof["weight"], 80.0)
        self.assertEqual(prof["bmi"], 25.2)

        bad = tools["update_profile"].invoke({"weight": 500.0})
        self.assertIn("error", bad)

    def test_pr_estimate_and_analysis_progress_and_plateau(self):
        self.assertEqual(estimate_1rm(100, 1), 100.0)
        self.assertEqual(estimate_1rm(100, 5), 116.7)

        # New PR progression
        summary = analyze_prs([
            {"exercise": "Bench Press", "weight_kg": 80, "reps": 5, "date": "2026-12-01"},
            {"exercise": "Bench Press", "weight_kg": 85, "reps": 5, "date": "2026-12-08"},
        ])
        self.assertEqual(summary["total_logs"], 2)
        bench = summary["lifts"][0]
        self.assertEqual(bench["status"], "new_pr")
        self.assertEqual(bench["delta_kg"], 5.0)
        self.assertGreater(bench["delta_1rm"], 0)

        # Plateau across last 3 stagnant entries
        plateau_summary = analyze_prs([
            {"exercise": "Squat", "weight_kg": 100, "reps": 5, "date": "2026-12-01"},
            {"exercise": "Squat", "weight_kg": 100, "reps": 5, "date": "2026-12-08"},
            {"exercise": "Squat", "weight_kg": 100, "reps": 4, "date": "2026-12-15"},
        ])
        squat = plateau_summary["lifts"][0]
        self.assertEqual(squat["status"], "plateau")
        self.assertIn("deload", squat["next_step"].lower())

    def test_pr_tools_log_and_review(self):
        state = {"records": [], "last_meal_items": [], "grocery_list": None}
        tools = {t.name: t for t in build_tools(_base_profile(), state=state)}

        r1 = tools["log_personal_record"].invoke({"exercise": "Deadlift", "weight_kg": 120, "reps": 5})
        self.assertEqual(r1["status"], "baseline")
        r2 = tools["log_personal_record"].invoke({"exercise": "Deadlift", "weight_kg": 130, "reps": 5})
        self.assertTrue(r2["is_new_pr"])
        self.assertEqual(r2["delta_kg"], 10.0)
        self.assertEqual(len(state["records"]), 2)

        rev = tools["review_personal_records"].invoke({"exercise": "Deadlift"})
        self.assertEqual(len(rev["lifts"]), 1)
        self.assertEqual(rev["lifts"][0]["best"]["weight_kg"], 130.0)

    def test_grocery_list_combines_duplicates_scales_days_and_groups(self):
        items = [
            {"food_id": "chicken_breast", "grams": 150},
            {"food_id": "chicken_breast", "grams": 200},
            {"food_id": "broccoli", "grams": 100},
            {"food_id": "banana", "grams": 120},
            {"food_id": "greek_yogurt_0", "grams": 200},
        ]
        grocery = build_grocery_list(items, days=7)
        self.assertEqual(grocery["days"], 7)
        self.assertEqual(grocery["total_items"], 4)

        by_cat = {c["name"]: c["items"] for c in grocery["categories"]}
        self.assertEqual(set(by_cat.keys()), {"protein", "dairy", "vegetables", "fruit"})
        chicken = by_cat["protein"][0]
        self.assertEqual(chicken["daily_grams"], 350.0)
        self.assertEqual(chicken["total_grams"], 2450.0)
        self.assertEqual(chicken["display_qty"], "2.45 kg")
        self.assertEqual(by_cat["vegetables"][0]["display_qty"], "700 g")

    def test_generate_grocery_list_tool_uses_validated_meal_plan(self):
        prof = _base_profile(goal="cut", target_kg=4.0, target_days=60)
        state = {"records": [], "last_meal_items": [], "grocery_list": None}
        tools = {t.name: t for t in build_tools(prof, state=state)}

        # Calling before any meal plan returns helpful error
        empty_res = tools["generate_grocery_list"].invoke({"days": 7})
        self.assertIn("error", empty_res)

        tools["validate_plan"].invoke({
            "items": [
                {"food_id": "chicken_breast", "grams": 350},
                {"food_id": "white_rice", "grams": 600},
                {"food_id": "oats_dry", "grams": 150},
                {"food_id": "olive_oil", "grams": 28},
            ]
        })
        grocery = tools["generate_grocery_list"].invoke({"days": 7})
        self.assertEqual(grocery["days"], 7)
        self.assertEqual(grocery["total_items"], 4)
        self.assertIsNotNone(state["grocery_list"])


class FakeLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        reply = self._responses[self.calls]
        self.calls += 1
        return reply


class TestAgentLoopAndRAG(unittest.TestCase):
    def test_run_agent_tool_flow_and_step_cap(self):
        prof = _base_profile()
        tools = build_tools(prof)

        # Normal tool call -> final answer
        llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[{"id": "call_1", "name": "check_goal_safety", "args": {}}],
            ),
            AIMessage(content="Your goal is safe!"),
        ])
        reply, trace = run_agent(llm, tools, [])
        self.assertEqual(reply, "Your goal is safe!")
        self.assertEqual(trace, ["check_goal_safety"])

        # Tool error recovery (unknown tool + tool failing) then final reply
        llm_err = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[{"id": "call_bad", "name": "nonexistent_tool", "args": {}}],
            ),
            AIMessage(content="Recovered cleanly."),
        ])
        reply_err, trace_err = run_agent(llm_err, tools, [])
        self.assertEqual(reply_err, "Recovered cleanly.")
        self.assertEqual(trace_err, ["nonexistent_tool"])

        # Step cap reached
        looping = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[{"id": f"c_{i}", "name": "check_goal_safety", "args": {}}]
            )
            for i in range(4)
        ])
        reply_cap, trace_cap = run_agent(looping, tools, [], max_steps=3)
        self.assertIn("couldn't finish", reply_cap.lower())
        self.assertEqual(len(trace_cap), 3)

    def test_run_agent_stringifies_empty_list_tool_and_nudges_empty_reply(self):
        @tool
        def empty_list_tool() -> list:
            """Return an empty list."""
            return []

        messages = []
        llm = FakeLLM([
            AIMessage(
                content="",
                tool_calls=[{"id": "c_empty", "name": "empty_list_tool", "args": {}}],
            ),
            AIMessage(content=""),
            AIMessage(content="Concise final answer."),
        ])
        reply, trace = run_agent(llm, [empty_list_tool], messages, max_steps=5)
        self.assertEqual(reply, "Concise final answer.")
        self.assertEqual(trace, ["empty_list_tool"])
        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIsInstance(tool_msgs[0].content, str)
        self.assertEqual(tool_msgs[0].content, "[]")

    def test_run_agent_switches_to_fallback_on_429(self):
        class RateLimitMidLoopLLM:
            def __init__(self):
                self.calls = 0

            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return AIMessage(
                        content="",
                        tool_calls=[{"id": "call_safe", "name": "check_goal_safety", "args": {}}],
                    )
                raise RuntimeError("Error code: 429 - rate_limit_exceeded")

        prof = _base_profile()
        tools = build_tools(prof)
        messages = []
        fallback = FakeLLM([AIMessage(content="Finished via OpenRouter fallback.")])
        reply, trace = run_agent(
            RateLimitMidLoopLLM(),
            tools,
            messages,
            fallback_llm=fallback,
        )
        self.assertEqual(reply, "Finished via OpenRouter fallback.")
        self.assertEqual(trace, ["check_goal_safety"])
        self.assertEqual(fallback.calls, 1)
        self.assertTrue(any(isinstance(m, ToolMessage) for m in messages))

    def test_search_knowledge_fallback_and_vector(self):
        # Fallback keyword search when index.json / GEMINI_API_KEY is absent
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GEMINI_API_KEY", None)
            results = rag.search_knowledge.invoke({"query": "squat depth knees core"})
        self.assertTrue(results)
        self.assertEqual(results[0]["source"], "exercise_form.md")

        # Vector cosine path when index.json exists and GEMINI_API_KEY is set
        fake_chunks = [
            {"source": "a.md", "title": "Unrelated", "text": "alpha", "vector": [1.0, 0.0]},
            {"source": "b.md", "title": "Target", "text": "beta", "vector": [0.0, 1.0]},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_index = Path(tmpdir) / "index.json"
            tmp_index.write_text(json.dumps(fake_chunks), encoding="utf-8")
            with patch.object(rag, "INDEX", tmp_index), \
                 patch.dict(os.environ, {"GEMINI_API_KEY": "fake-key"}), \
                 patch.object(rag, "embed", return_value=[0.0, 1.0]):
                vec_results = rag.search_knowledge.invoke({"query": "target"})
        self.assertEqual(vec_results[0]["source"], "b.md")


class TestFlaskApp(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self._orig_db = storage.DB_PATH
        storage.DB_PATH = Path(self._tmpdir.name) / "test_gymhelper.db"
        gym_app.app.config["TESTING"] = True
        self.client = gym_app.app.test_client()

    def tearDown(self):
        storage.DB_PATH = self._orig_db
        self._tmpdir.cleanup()

    def test_landing_page_renders_gym_hero_and_coach_cta(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("/static/assets/hero.jpg", html)
        self.assertIn("/static/style.css", html)
        self.assertIn("/static/script.js", html)
        self.assertIn("Lift with real numbers", html)
        self.assertIn("Eat for your macros", html)
        self.assertIn("Coached by GymHelper", html)
        self.assertIn("Start Coaching", html)
        self.assertIn('href="/chat"', html)
        self.assertIn('href="/setup"', html)

    def test_landing_page_entrance_accessibility_and_nojs_contract(self):
        static_dir = Path(__file__).resolve().parent.parent / "static"
        hero_asset = static_dir / "assets" / "hero.jpg"
        self.assertTrue(hero_asset.exists())
        self.assertLess(hero_asset.stat().st_size, 2 * 1024 * 1024)

        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertNotIn("cdn.tailwindcss.com", html)
        self.assertIn("GymHelper", html)
        self.assertIn("AI strength and nutrition coach", html)
        self.assertIn("Calibrating", html)
        self.assertIn("Lift with real numbers", html)
        self.assertIn("Eat for your macros", html)
        self.assertIn("Coached by GymHelper", html)
        self.assertIn("Scroll", html)
        self.assertIn("Features", html)
        self.assertIn("How it works", html)
        self.assertIn("Coach", html)

        # Every wired static file and destination route serves HTTP 200 cleanly
        for path in ("/static/style.css", "/static/script.js", "/static/assets/hero.jpg", "/setup", "/chat"):
            with self.client.get(path) as asset_resp:
                self.assertEqual(asset_resp.status_code, 200, f"Expected 200 for {path}")
                self.assertGreater(len(asset_resp.data), 0)

        css = (static_dir / "style.css").read_text(encoding="utf-8")
        js = (static_dir / "script.js").read_text(encoding="utf-8")
        self.assertIn("prefers-reduced-motion: reduce", css)
        self.assertIn("@media (max-width: 767px)", css)
        self.assertIn("prefers-reduced-motion: reduce", js)

    def test_onboarding_renders_full_body_and_activity_level(self):
        resp = self.client.get("/setup")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn('data-split="full_body"', html)
        self.assertIn('name="activity_level"', html)

    def test_submit_workout_full_body_and_diet_and_malformed(self):
        # Full body workout submit
        resp = self.client.post(
            "/submit",
            data={
                "weight": "80",
                "height": "180",
                "age": "24",
                "sex": "male",
                "activity_level": "active",
                "goal": "bulk",
                "plan_mode": "workout",
                "split": "full_body",
                "target_kg": "4",
                "target_days": "60",
            },
            follow_redirects=True,
        )
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("Full Body Split", html)
        self.assertNotIn("None", html)

        # Diet submit with blank target_kg/days falls back cleanly without "None"
        resp_diet = self.client.post(
            "/submit",
            data={
                "weight": "bad",
                "height": "0",
                "age": "not-an-int",
                "sex": "unknown",
                "activity_level": "invalid",
                "goal": "cut",
                "plan_mode": "diet",
                "target_kg": "",
                "target_days": "",
            },
            follow_redirects=True,
        )
        self.assertEqual(resp_diet.status_code, 200)
        diet_html = resp_diet.get_data(as_text=True)
        self.assertIn("4.0 kg in 60 days", diet_html)
        self.assertNotIn("None", diet_html)

    def test_api_chat_and_session_cookie_cap(self):
        long_reply = "Plan details: " + ("x" * 2000)

        def make_fake_model():
            return FakeLLM([
                AIMessage(
                    content="",
                    tool_calls=[{"id": "t1", "name": "update_profile", "args": {"weight": 78.5}}],
                ),
                AIMessage(content=long_reply),
            ])

        with patch.object(gym_app, "get_ai_model", side_effect=make_fake_model):
            for i in range(8):
                resp = self.client.post(
                    "/api/chat",
                    json={"message": f"Update my weight and plan #{i}"},
                )
                self.assertEqual(resp.status_code, 200)
                payload = resp.get_json()
                self.assertEqual(payload["response"], long_reply)
                self.assertEqual(payload["trace"], ["update_profile"])
                self.assertEqual(payload["profile"]["weight"], 78.5)
                self.assertIn("plan", payload)
                self.assertEqual(payload["plan"]["targets"], targets(payload["profile"]))
                self.assertEqual(payload["plan"]["safety"], safety(payload["profile"]))

        # Verify stored session cookie remains comfortably under 4 KB
        cookie_val = self.client.get_cookie("session")
        self.assertIsNotNone(cookie_val)
        self.assertLess(len(cookie_val.value), 4096)

    def test_user_identity_recognition_and_isolation(self):
        # Submit as Khaled
        r1 = self.client.post(
            "/submit",
            data={
                "username": "Khaled",
                "weight": "82",
                "height": "180",
                "age": "24",
                "sex": "male",
                "activity_level": "active",
                "goal": "cut",
                "plan_mode": "diet",
                "target_kg": "4",
                "target_days": "60",
            },
            follow_redirects=True,
        )
        self.assertEqual(r1.status_code, 200)
        self.assertIn("Hey Khaled!", r1.get_data(as_text=True))

        self.client.post("/api/plans", json={
            "plan_type": "meal",
            "title": "Khaled Cut Plan",
            "content": "- Chicken & rice",
        })

        # Switch to a different user Sara
        sara_client = gym_app.app.test_client()
        r2 = sara_client.post(
            "/submit",
            data={
                "username": "Sara",
                "weight": "60",
                "height": "165",
                "age": "23",
                "sex": "female",
                "activity_level": "moderate",
                "goal": "bulk",
                "plan_mode": "workout",
                "split": "full_body",
            },
            follow_redirects=True,
        )
        self.assertEqual(r2.status_code, 200)
        self.assertIn("Hey Sara!", r2.get_data(as_text=True))
        sara_plans = sara_client.get("/api/plans").get_json()["plans"]
        self.assertEqual(sara_plans, [])

        # Lookup Khaled from /api/user recognizes his profile and saved plans
        lookup = sara_client.get("/api/user?username=khaled").get_json()
        self.assertTrue(lookup["found"])
        self.assertEqual(lookup["display_name"], "Khaled")
        self.assertEqual(lookup["profile"]["weight"], 82.0)
        self.assertEqual(lookup["plan_count"], 1)

    def test_saved_plans_crud_and_ai_tools(self):
        # Tool-level save_plan & get_saved_plans
        tools = {t.name: t for t in build_tools(_base_profile())}
        saved = tools["save_plan"].invoke({
            "plan_type": "workout",
            "title": "Full Body A",
            "content": "- Squat 3x5\n- Bench 3x8",
        })
        self.assertTrue(saved["saved"])
        listed = tools["get_saved_plans"].invoke({"plan_type": "workout"})
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["title"], "Full Body A")

        # HTTP CRUD via /api/plans and /api/plans/<id>
        self.client.post("/submit", data={"username": "Alex", "weight": "75", "height": "178", "age": "25"})
        create_res = self.client.post("/api/plans", json={
            "plan_type": "meal",
            "title": "Cut Day 1",
            "content": "- Oats 80g\n- Chicken 200g",
        })
        self.assertEqual(create_res.status_code, 200)
        plan_id = create_res.get_json()["plan"]["id"]
        self.assertEqual(len(self.client.get("/api/plans").get_json()["plans"]), 1)

        del_res = self.client.delete(f"/api/plans/{plan_id}")
        self.assertEqual(del_res.status_code, 200)
        self.assertTrue(del_res.get_json()["deleted"])
        self.assertEqual(self.client.get("/api/plans").get_json()["plans"], [])

    def test_per_user_context_window_bounds(self):
        uid = "ctx_tester"
        storage.upsert_user(uid, "Tester", gym_app.normalize_profile({}))

        # Insert 10 messages of 400 chars each (~100 tokens each = ~1000 tokens total)
        for i in range(10):
            role = "user" if i % 2 == 0 else "assistant"
            storage.append_message(uid, role, f"msg-{i} " + ("a" * 390))

        # Bounded by max_messages=4
        ctx_msgs = storage.get_context_window(uid, max_messages=4, max_tokens=2000)
        self.assertEqual(ctx_msgs["message_count"], 4)
        self.assertTrue(ctx_msgs["messages"][0]["content"].startswith("msg-6"))
        self.assertTrue(ctx_msgs["messages"][-1]["content"].startswith("msg-9"))

        # Bounded by max_tokens=250 (fits at most 2 messages of ~100 tokens each)
        ctx_tok = storage.get_context_window(uid, max_messages=12, max_tokens=250)
        self.assertLessEqual(ctx_tok["used_tokens"], 250)
        self.assertEqual(ctx_tok["message_count"], 2)
        self.assertTrue(ctx_tok["messages"][0]["content"].startswith("msg-8"))

        # /api/chat/clear resets chat history without deleting saved plans
        self.client.post("/submit", data={"username": "ClearUser", "weight": "75", "height": "178", "age": "25"})
        self.client.post("/api/plans", json={"plan_type": "meal", "title": "Keep Me", "content": "- Eggs 150g"})
        with patch.object(gym_app, "get_ai_model", return_value=FakeLLM([AIMessage(content="Hello!")])):
            chat_res = self.client.post("/api/chat", json={"message": "Hi coach"})
        self.assertGreater(chat_res.get_json()["context"]["message_count"], 0)

        clear_res = self.client.post("/api/chat/clear")
        self.assertEqual(clear_res.status_code, 200)
        self.assertEqual(clear_res.get_json()["context"]["message_count"], 0)
        self.assertEqual(len(self.client.get("/api/plans").get_json()["plans"]), 1)

    def test_token_minimization_compression_and_tool_selection(self):
        # User input compression removes filler & repeated words while preserving numbers/units
        verbose = (
            "Hey coach, could you please honestly help me to basically build a really really "
            "solid cut meal plan for 82.5 kg over 60 days and bench 100 kg x 5???"
        )
        compressed = compress_user_input(verbose)
        self.assertLess(len(compressed), len(verbose))
        self.assertIn("82.5 kg", compressed)
        self.assertIn("60 days", compressed)
        self.assertIn("100 kg x 5", compressed)
        self.assertNotIn("???", compressed)

        # History compression strips markdown noise and caps older turns more tightly
        history = [
            {"role": "user", "content": "**Please** help me with my **Full Body** workout " + ("x" * 300)},
            {"role": "assistant", "content": "## Plan\n- Squat 3x5\n- Bench 3x8\n" + ("y" * 300)},
            {"role": "user", "content": "What about **protein** target?"},
            {"role": "assistant", "content": "- Aim for **135 g** protein daily."},
        ]
        comp_hist = compress_history_for_prompt(history)
        self.assertEqual(len(comp_hist), 4)
        self.assertLessEqual(len(comp_hist[0]["content"]), 200)
        self.assertNotIn("**", comp_hist[0]["content"])
        self.assertIn("135 g", comp_hist[-1]["content"])

        # Tool pruning binds only relevant subset (< 12 total tools)
        all_tools = build_tools(_base_profile(plan_mode="workout")) + [rag.search_knowledge]
        workout_tools = {t.name for t in select_tools(all_tools, {"plan_mode": "workout"}, "Build my pull workout")}
        self.assertIn("search_exercises", workout_tools)
        self.assertNotIn("generate_grocery_list", workout_tools)
        self.assertLess(len(workout_tools), len(all_tools))

        pr_tools = {t.name for t in select_tools(all_tools, {"plan_mode": "workout"}, "Log my bench press 90kg x 5 PR")}
        self.assertIn("log_personal_record", pr_tools)
        self.assertIn("review_personal_records", pr_tools)

        # /api/chat reports token_stats with reduced tools and compressed input
        with patch.object(gym_app, "get_ai_model", return_value=FakeLLM([AIMessage(content="- Pull-ups 3x8")])):
            res = self.client.post("/api/chat", json={"message": verbose})
        self.assertEqual(res.status_code, 200)
        stats = res.get_json()["token_stats"]
        self.assertLessEqual(stats["input_tokens_compressed"], stats["input_tokens_raw"])
        self.assertLess(stats["tools_bound"], stats["tools_total"])

    def test_api_preview_and_chat_plan_panel(self):
        # Safe preview matches targets() and safety()
        req = {
            "weight": 82,
            "height": 180,
            "age": 24,
            "sex": "male",
            "activity_level": "active",
            "goal": "cut",
            "plan_mode": "diet",
            "split": "full_body",
            "target_kg": 5.0,
            "target_days": 90,
        }
        resp = self.client.post("/api/preview", json=req)
        self.assertEqual(resp.status_code, 200)
        preview = resp.get_json()
        norm = gym_app.normalize_profile(req)
        self.assertEqual(preview["bmi"], norm["bmi"])
        self.assertEqual(preview["targets"], targets(norm))
        self.assertEqual(preview["safety"], safety(norm))
        self.assertEqual(sum(preview["macro_pct"].values()), 100)

        # Unsafe preview flags safety problem
        unsafe_resp = self.client.post(
            "/api/preview",
            json={**req, "target_kg": 10.0, "target_days": 14},
        )
        self.assertEqual(unsafe_resp.status_code, 200)
        self.assertFalse(unsafe_resp.get_json()["safety"]["safe"])

        # GET /chat renders calculated target kcal in the plan panel
        chat_resp = self.client.post("/submit", data=req, follow_redirects=True)
        self.assertEqual(chat_resp.status_code, 200)
        chat_html = chat_resp.get_data(as_text=True)
        self.assertIn(f"{targets(norm)['kcal']} kcal", chat_html)
        self.assertNotIn("None", chat_html)

    def test_api_prs_analyze_and_grocery_list_and_chat_sync(self):
        pr_resp = self.client.post(
            "/api/prs/analyze",
            json={
                "records": [
                    {"exercise": "Bench Press", "weight_kg": 80, "reps": 5, "date": "2026-12-01"},
                    {"exercise": "Bench Press", "weight_kg": 85, "reps": 5, "date": "2026-12-10"},
                ]
            },
        )
        self.assertEqual(pr_resp.status_code, 200)
        pr_data = pr_resp.get_json()
        self.assertEqual(pr_data["summary"]["lifts"][0]["status"], "new_pr")

        g_resp = self.client.post(
            "/api/grocery-list",
            json={
                "days": 3,
                "items": [
                    {"food_id": "chicken_breast", "grams": 200},
                    {"food_id": "chicken_breast", "grams": 150},
                    {"food_id": "broccoli", "grams": 100},
                ],
            },
        )
        self.assertEqual(g_resp.status_code, 200)
        g_data = g_resp.get_json()
        self.assertEqual(g_data["days"], 3)
        self.assertEqual(g_data["total_items"], 2)

        # /api/chat syncs PR logs and grocery list returned by tools without bloating session cookie
        def make_tool_model():
            return FakeLLM([
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "t_pr",
                            "name": "log_personal_record",
                            "args": {"exercise": "Squat", "weight_kg": 110, "reps": 5},
                        },
                        {
                            "id": "t_groc",
                            "name": "generate_grocery_list",
                            "args": {
                                "days": 7,
                                "items": [{"food_id": "salmon", "grams": 150}],
                            },
                        },
                    ],
                ),
                AIMessage(content="Logged Squat PR and built your 7-day grocery list."),
            ])

        with patch.object(gym_app, "get_ai_model", side_effect=make_tool_model):
            chat_res = self.client.post(
                "/api/chat",
                json={"message": "Log my squat 110x5 and make a 7 day grocery list"},
            )
        self.assertEqual(chat_res.status_code, 200)
        body = chat_res.get_json()
        self.assertEqual(len(body["records"]), 1)
        self.assertEqual(body["records"][0]["exercise"], "Squat")
        self.assertEqual(body["grocery_list"]["days"], 7)
        self.assertEqual(body["grocery_list"]["total_items"], 1)

        cookie_val = self.client.get_cookie("session")
        self.assertIsNotNone(cookie_val)
        self.assertLess(len(cookie_val.value), 4096)

    def test_api_chat_rate_limit_429(self):
        class RateLimitLLM:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                raise RuntimeError("Error code: 429 - rate limit exceeded")

        with patch.object(gym_app, "get_ai_model", return_value=RateLimitLLM()), \
             patch.object(gym_app, "get_fallback_model", return_value=None):
            resp = self.client.post("/api/chat", json={"message": "Build my diet"})
        self.assertEqual(resp.status_code, 429)
        self.assertIn("rate limit", resp.get_json()["error"].lower())

    def test_api_chat_uses_openrouter_fallback_on_429(self):
        class RateLimitLLM:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                raise RuntimeError("Error code: 429 - rate limit exceeded")

        fallback = FakeLLM([AIMessage(content="OpenRouter free model reply.")])
        with patch.object(gym_app, "get_ai_model", return_value=RateLimitLLM()), \
             patch.object(gym_app, "get_fallback_model", return_value=fallback):
            resp = self.client.post("/api/chat", json={"message": "Give me workout tips"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["response"], "OpenRouter free model reply.")

    def test_get_fallback_model_config(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("OPENROUTER_API_KEY", None)
            os.environ.pop("OPENROUTER_MODEL", None)
            self.assertIsNone(gym_app.get_fallback_model())

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-or-test"}, clear=False):
            os.environ.pop("OPENROUTER_MODEL", None)
            model = gym_app.get_fallback_model()
            self.assertIsNotNone(model)
            self.assertEqual(model.model_name, "openrouter/free")
            self.assertEqual(model.openai_api_base, "https://openrouter.ai/api/v1")

        with patch.dict(
            os.environ,
            {"OPENROUTER_API_KEY": "sk-or-test", "OPENROUTER_MODEL": "meta-llama/llama-3.3-70b-instruct:free"},
            clear=False,
        ):
            custom = gym_app.get_fallback_model()
            self.assertEqual(custom.model_name, "meta-llama/llama-3.3-70b-instruct:free")


if __name__ == "__main__":
    unittest.main()

