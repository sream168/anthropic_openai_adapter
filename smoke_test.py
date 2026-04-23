"""Basic local smoke test for conversion logic.

Run:
    python smoke_test.py
"""

from __future__ import annotations

import json

import app


def main() -> None:
    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 128,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "帮我读取 README"}]},
        ],
        "tools": [
            {
                "name": "Read",
                "description": "Read file contents",
                "input_schema": {
                    "type": "object",
                    "properties": {"file_path": {"type": "string"}},
                    "required": ["file_path"],
                },
            }
        ],
        "tool_choice": {"type": "auto"},
    }

    prepared, removed_tool_ids = app.prepare_anthropic_body(body, app.CONFIG)
    target = app.resolve_model_target(prepared["model"], app.CONFIG)
    openai_payload, input_tokens_est = app.anthropic_to_openai_payload(prepared, target, removed_tool_ids)

    print("=== Converted OpenAI payload ===")
    print(json.dumps(openai_payload, ensure_ascii=False, indent=2))
    print(f"Estimated input tokens: {input_tokens_est}")

    fake_upstream = {
        "id": "chatcmpl_demo",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "我来调用工具",
                    "tool_calls": [
                        {
                            "id": "call_demo_1",
                            "type": "function",
                            "function": {
                                "name": "Read",
                                "arguments": '{"file_path":"README.md"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 42, "completion_tokens": 13},
    }

    anthropic_response = app.openai_response_to_anthropic(fake_upstream, prepared["model"], input_tokens_est)
    print("\n=== Converted Anthropic response ===")
    print(json.dumps(anthropic_response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
