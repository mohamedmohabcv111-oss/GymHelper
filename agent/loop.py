import json
import re
import time
from langchain_core.messages import HumanMessage, ToolMessage


def _is_rate_limit(err):
    """Return True if an exception looks like an HTTP 429 rate-limit error."""
    msg = str(err).lower()
    return "429" in msg or "rate limit" in msg or "rate_limit" in msg


def _invoke_once(model, messages):
    """Invoke model, sleeping once only for very short (<=5s) burst waits."""
    try:
        return model.invoke(messages)
    except Exception as err:
        msg = str(err)
        match = re.search(r"try again in (\d+(?:\.\d+)?)s", msg, re.I)
        if _is_rate_limit(err) and match:
            wait = float(match.group(1))
            if wait <= 5.0:
                time.sleep(min(wait + 0.5, 5.5))
                return model.invoke(messages)
        raise


def run_agent(llm, tools, messages, max_steps=10, fallback_llm=None):
    """Run a bounded tool-calling loop, switching to fallback_llm on rate limit."""
    active_model = llm.bind_tools(tools)
    using_fallback = False
    by_name = {t.name: t for t in tools}
    trace = []
    nudged = False
    validate_nudged = False

    for _ in range(max_steps):
        try:
            if using_fallback or fallback_llm is None:
                reply = _invoke_once(active_model, messages)
            else:
                reply = active_model.invoke(messages)
        except Exception as err:
            if not using_fallback and fallback_llm is not None and _is_rate_limit(err):
                using_fallback = True
                active_model = fallback_llm.bind_tools(tools)
                reply = _invoke_once(active_model, messages)
            else:
                raise

        messages.append(reply)
        if not getattr(reply, "tool_calls", None):
            text = (reply.content or "").strip()
            if text:
                if (
                    "search_foods" in trace
                    and "validate_plan" not in trace
                    and "validate_plan" in by_name
                    and not validate_nudged
                ):
                    validate_nudged = True
                    messages.append(
                        HumanMessage(
                            content="Call validate_plan with the exact food_ids and grams first, then present the validated meal plan with real totals."
                        )
                    )
                    continue
                return text, trace
            if not nudged:
                nudged = True
                messages.append(HumanMessage(content="Give a concise final answer now."))
                continue
            return "I couldn't finish the plan. Try a narrower request.", trace

        for call in reply.tool_calls:
            name = call["name"]
            trace.append(name)
            tool_fn = by_name.get(name)
            if not tool_fn:
                messages.append(
                    ToolMessage(
                        content=f"Unknown tool: {name}",
                        tool_call_id=call["id"],
                    )
                )
                continue

            try:
                result = tool_fn.invoke(call)
                if isinstance(result, ToolMessage):
                    if not isinstance(result.content, str):
                        content = json.dumps(result.content, separators=(",", ":"))
                    else:
                        content = result.content
                else:
                    content = (
                        result
                        if isinstance(result, str)
                        else json.dumps(result, separators=(",", ":"))
                    )
                if len(content) > 1400:
                    content = content[:1397] + "..."
                result = ToolMessage(content=content, tool_call_id=call["id"])
            except Exception as error:  # Let the model see the error and recover.
                result = ToolMessage(
                    content=f"Tool failed: {error}",
                    tool_call_id=call["id"],
                )
            messages.append(result)

    return "I couldn't finish the plan. Try a narrower request.", trace
