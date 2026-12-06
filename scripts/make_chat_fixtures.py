"""Render a set of chat conversations with the official Qwen4 encoder (`encoding_qwen4.py`).

The Rust template (`crates/cli/src/chat`) must reproduce each conversation's segments byte for
byte, with the same `allow_special` flag (data segments are tokenized without control tokens).

Run with the pyref venv (no tokenizer needed, segment construction is pure Python):
    $REFS/pyref/.venv/bin/python scripts/make_chat_fixtures.py
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REFS = ROOT.parent / "refs"
ENCODER = REFS / "qwen4-hf" / "encoding_qwen4.py"
OUT = ROOT / "tests" / "fixtures" / "chat-template" / "cases.json"

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Météo actuelle d'une ville",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "Nom de la ville"},
                "days": {"type": "integer"},
                "metric": {"type": "boolean"},
            },
            "required": ["city"],
        },
    },
}
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Web search",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "filters": {"type": "object"}}},
    },
}
# A bare function schema and a `{"function": ...}` wrapper without `type`: both get normalized.
BARE_TOOL = {"name": "now", "description": "Current time", "parameters": {"type": "object", "properties": {}}}
WRAPPED_TOOL = {"function": {"name": "echo", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}}

TOOL_ROUND_TRIP = [
    {"role": "user", "content": "Quel temps fait-il à Paris et à Lyon ?"},
    {
        "role": "assistant",
        "content": "",
        "reasoning_content": "  Two cities, two calls.\n",
        "tool_calls": [
            {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 2, "metric": True})}},
            {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Lyon\"}"}},
        ],
    },
    # Out of order on purpose: the encoder sorts the run by tool_call_id.
    {"role": "tool", "tool_call_id": "call_b", "content": "Lyon : 18 °C"},
    {"role": "tool", "tool_call_id": "call_a", "content": "Paris : 21 °C, soleil"},
    {"role": "assistant", "content": "Il fait 21 °C à Paris et 18 °C à Lyon.  "},
    {"role": "user", "content": "Merci !"},
]

CASES = [
    {"name": "single_user_default", "messages": [{"role": "user", "content": "Bonjour"}]},
    *[
        {"name": f"single_user_{effort}", "messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": effort}
        for effort in ("off", "low", "high", "xhigh")
    ],
    {
        "name": "system_and_user",
        "messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "2+2?"}],
        "reasoning_effort": "low",
    },
    {
        "name": "developer_role",
        "messages": [{"role": "developer", "content": "Answer in French."}, {"role": "user", "content": "Hello"}],
    },
    {
        "name": "content_parts",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}]}],
        "reasoning_effort": "off",
    },
    {
        "name": "multi_turn_reasoning_history",
        "messages": [
            {"role": "user", "content": "What is 3*4?"},
            {"role": "assistant", "content": "\n12\n", "reasoning_content": "\n3 times 4 is 12.\n\n"},
            {"role": "user", "content": "And 5*6?"},
        ],
        "reasoning_effort": "high",
    },
    {
        "name": "multi_turn_effort_off_no_reasoning",
        "messages": [
            {"role": "user", "content": "Ping"},
            {"role": "assistant", "content": "Pong"},
            {"role": "user", "content": "Again"},
        ],
        "reasoning_effort": "off",
    },
    {
        "name": "reasoning_alias_and_parts",
        "messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": [{"type": "text", "text": "  A"}, {"type": "text", "text": "B  "}], "reasoning": [{"type": "text", "text": "think"}]},
            {"role": "user", "content": "Q2"},
        ],
    },
    {
        "name": "tools_no_system",
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [WEATHER_TOOL],
        "reasoning_effort": "off",
    },
    {
        "name": "tools_with_system",
        "messages": [{"role": "system", "content": "Use tools when useful."}, {"role": "user", "content": "Search Rust axum"}],
        "tools": [WEATHER_TOOL, SEARCH_TOOL, BARE_TOOL, WRAPPED_TOOL],
        "reasoning_effort": "xhigh",
    },
    {
        "name": "tool_round_trip",
        "messages": TOOL_ROUND_TRIP,
        "tools": [WEATHER_TOOL],
    },
    {
        "name": "tool_round_trip_off",
        "messages": TOOL_ROUND_TRIP,
        "tools": [WEATHER_TOOL],
        "reasoning_effort": "off",
    },
    {
        "name": "tool_call_typed_arguments",
        "messages": [
            {"role": "user", "content": "Search"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "search", "arguments": json.dumps({"query": "naïve café", "filters": {"lang": "fr", "max": 3, "tags": ["a", "b"]}, "limit": 2.5, "safe": False, "none": None}, ensure_ascii=False)},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "result 1"}]},
        ],
        "tools": [SEARCH_TOOL],
        "reasoning_effort": "low",
    },
    {
        "name": "tool_results_unmatched_ids",
        "messages": [
            {"role": "user", "content": "Go"},
            {"role": "assistant", "content": "Calling.", "tool_calls": [{"id": "x", "type": "function", "function": {"name": "now", "arguments": ""}}]},
            {"role": "tool", "tool_call_id": "unknown", "content": "late"},
            {"role": "tool", "tool_call_id": "x", "content": "12:00"},
        ],
        "tools": [BARE_TOOL],
    },
]


def load_encoder():
    spec = importlib.util.spec_from_file_location("encoding_qwen4", ENCODER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module.Qwen4ChatEncoder(tokenizer=None)


def main():
    encoder = load_encoder()
    out = []
    for case in CASES:
        segments = encoder.encode(
            case["messages"],
            case.get("tools"),
            add_generation_prompt=True,
            reasoning_effort=case.get("reasoning_effort"),
        )
        out.append({**case, "segments": [[s.text, s.allow_special] for s in segments if s.text]})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"{len(out)} conversations -> {OUT}")


if __name__ == "__main__":
    main()
