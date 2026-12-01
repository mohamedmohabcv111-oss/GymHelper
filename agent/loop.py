from langchain_core.messages import ToolMessage


def run_agent(llm, tools, messages, max_steps=6):
    """Run a bounded tool-calling loop and return (reply_text, tool_trace)."""
    model = llm.bind_tools(tools)
    by_name = {t.name: t for t in tools}
    trace = []

    for _ in range(max_steps):
        reply = model.invoke(messages)
        messages.append(reply)
        if not getattr(reply, "tool_calls", None):
            return (reply.content or ""), trace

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
            except Exception as error:  # Let the model see the error and recover.
                result = ToolMessage(
                    content=f"Tool failed: {error}",
                    tool_call_id=call["id"],
                )
            messages.append(result)

    return "I couldn't finish the plan. Try a narrower request.", trace

