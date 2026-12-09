// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Reject inputs that the selected route explicitly disables.

use serde_json::Value;
use switchyard_protocol::LlmRequest;
use switchyard_runner::ModelCapabilities;

/// Return the first explicitly disabled capability used by decoded or preserved input.
///
/// This is a delegation, deliberately. The same question is asked twice on the way to a
/// provider: once here, before dispatch, and once in the runner, to decide which members of a
/// pool a request may be sent to. Two implementations of it are not redundancy, they are a
/// correctness hazard — they agree today and diverge silently the first time either is edited.
/// Measured on this change: the runner's copy had grown an unconditional audio refusal the
/// ingress did not have, which would have removed every target from the speech lanes instead
/// of filtering one, and its tool predicate had stopped excluding `tool_choice: "none"`.
///
/// So the runner owns the rule and this call site reads it. The gate and the filter can now
/// only ever give the same answer.
pub(crate) fn unsupported_capability(
    capabilities: ModelCapabilities,
    request: &LlmRequest,
    body: &Value,
) -> Option<&'static str> {
    switchyard_runner::request_fit::unsupported_capability(capabilities, request, body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use switchyard_translation::WireFormat::{AnthropicMessages, OpenAiChat, OpenAiResponses};
    use switchyard_translation::{WireFormat, decode_request, encode_request};

    type TestResult<T = ()> = Result<T, Box<dyn std::error::Error>>;

    /// The gate and the pool filter are one rule, and this is the test that says so.
    ///
    /// Every suite below checks behaviour. This one checks the property that makes the
    /// behaviour trustworthy: whatever the ingress decides here is exactly what the runner
    /// decides when it filters a target pool. If someone gives one of them a new case and not
    /// the other, this fails even when both suites still pass.
    #[test]
    fn the_ingress_gate_and_the_runner_filter_are_the_same_rule() -> TestResult {
        let cases = [
            (
                OpenAiChat,
                json!({"messages": [{"role": "user", "content": "hello"}],
                       "tools": [{"type": "function",
                                  "function": {"name": "f", "parameters": {}}}]}),
            ),
            (
                OpenAiChat,
                json!({"messages": [{"role": "user", "content": "hello"}],
                       "tool_choice": "none"}),
            ),
            (
                OpenAiChat,
                json!({"messages": [{"role": "user", "content": [
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}]}]}),
            ),
            (
                OpenAiResponses,
                json!({"input": [{"role": "user", "content": [
                    {"type": "input_video", "video_url": "https://example.test/c.mp4"}]}]}),
            ),
            (
                AnthropicMessages,
                json!({"messages": [{"role": "user", "content": "hello"}],
                       "thinking": {"type": "enabled", "budget_tokens": 1024}}),
            ),
        ];
        let declarations = [
            ModelCapabilities::default(),
            ModelCapabilities {
                tool_calling: Some(false),
                ..Default::default()
            },
            ModelCapabilities {
                reasoning: Some(false),
                ..Default::default()
            },
            ModelCapabilities {
                video: Some(true),
                ..Default::default()
            },
            ModelCapabilities {
                tool_call_replay: Some(false),
                ..Default::default()
            },
        ];
        for (format, body) in cases {
            let request = decode_request(format, &body)?;
            for capabilities in declarations {
                assert_eq!(
                    unsupported_capability(capabilities, &request, &body),
                    switchyard_runner::request_fit::unsupported_capability(
                        capabilities, &request, &body
                    ),
                    "ingress and runner disagreed for {capabilities:?} on {body}"
                );
            }
        }
        Ok(())
    }

    // Decode each fixture so disabled, enabled, and unset cases use the same request.
    fn assert_requires_capability(
        format: WireFormat,
        body: &Value,
        disabled: ModelCapabilities,
        capability: &str,
    ) -> TestResult<LlmRequest> {
        let request = decode_request(format, body)?;
        for (capabilities, expected) in [
            (disabled, Some(capability)),
            (ModelCapabilities::default(), None),
            (
                ModelCapabilities {
                    tool_calling: Some(true),
                    reasoning: Some(true),
                    vision: Some(true),
                    ..Default::default()
                },
                None,
            ),
        ] {
            assert_eq!(
                unsupported_capability(capabilities, &request, body),
                expected,
                "{body}"
            );
        }
        Ok(request)
    }

    // Tool controls and history, including MCP approvals, can survive forwarding
    // without appearing in decoded tools.
    #[test]
    fn rejects_tool_controls_and_history_preserved_outside_normalized_tools() -> TestResult {
        let capabilities = ModelCapabilities {
            tool_calling: Some(false),
            ..Default::default()
        };
        for body in [
            json!({"input": "hello", "tools": [{"type": "web_search"}]}),
            json!({"input": "hello", "functions": [{"name": "lookup", "parameters": {"type": "object"}}]}),
            json!({"input": "hello", "tool_choice": "auto"}),
            json!({"input": "hello", "tool_choice": {"type": "web_search"}}),
            json!({"input": "hello", "parallel_tool_calls": true}),
            json!({"input": [{"type": "additional_tools", "tools": []}]}),
            json!({"input": [{"type": "shell_call", "id": "shell_1", "call_id": "call_1", "action": {"commands": ["pwd"]}}]}),
            json!({"input": [{"type": "function_call_output", "call_id": "call_1", "output": "done"}]}),
            json!({"input": [{"type": "mcp_list_tools", "server_label": "server", "tools": []}]}),
            json!({"input": [{"type": "mcp_approval_request", "id": "approval_1", "name": "lookup", "arguments": "{}", "server_label": "server"}]}),
            json!({"input": [{"type": "mcp_approval_response", "approval_request_id": "approval_1", "approve": true}]}),
            json!({"input": [{"type": "mcp_approval_response", "approval_request_id": "approval_1", "approve": false}]}),
        ] {
            assert_requires_capability(OpenAiResponses, &body, capabilities, "tool_calling")?;
        }
        let body = json!({"messages": [{"role": "user", "content": "hello"}], "tools": [], "functions": []});
        let request = decode_request(OpenAiChat, &body)?;
        assert_eq!(unsupported_capability(capabilities, &request, &body), None);
        Ok(())
    }

    /// A control that explicitly says "no tool" is not a request for a tool.
    ///
    /// Every spelling below is a caller stating that no tool should be called, and each can be
    /// sent alongside real tool definitions. Treating the key's presence as intent answered
    /// `true` here and refused a request that had just declined — measured on the runner's copy
    /// of this rule, where `tool_choice`, `function_call` and `parallel_tool_calls` were read for
    /// presence only.
    ///
    /// Chat is the wire under test because it is the one whose decoder splits the spelling: the
    /// bare string "none" normalizes to `ToolChoice::None` while the object form
    /// `{"type": "none"}` is preserved as `ToolChoice::Raw`. The runner's suite covers the same
    /// rule from its own side.
    #[test]
    fn a_control_that_declines_tools_is_not_a_tool_request() -> TestResult {
        let capabilities = ModelCapabilities {
            tool_calling: Some(false),
            ..Default::default()
        };
        for body in [
            json!({"messages": [{"role": "user", "content": "hello"}], "tool_choice": "none"}),
            json!({"messages": [{"role": "user", "content": "hello"}],
                   "tool_choice": {"type": "none"}}),
            json!({"messages": [{"role": "user", "content": "hello"}],
                   "function_call": "none"}),
            json!({"messages": [{"role": "user", "content": "hello"}],
                   "parallel_tool_calls": false}),
        ] {
            let request = decode_request(OpenAiChat, &body)?;
            assert_eq!(
                unsupported_capability(capabilities, &request, &body),
                None,
                "declining tools must not be read as requesting them: {body}"
            );
        }
        // The positive spelling still refuses.
        for body in [
            json!({"messages": [{"role": "user", "content": "hello"}], "tool_choice": "auto"}),
            json!({"messages": [{"role": "user", "content": "hello"}],
                   "parallel_tool_calls": true}),
            json!({"messages": [{"role": "user", "content": "hello"}],
                   "function_call": {"name": "f"}}),
        ] {
            let request = decode_request(OpenAiChat, &body)?;
            assert_eq!(
                unsupported_capability(capabilities, &request, &body),
                Some("tool_calling"),
                "{body}"
            );
        }
        Ok(())
    }

    // Preserved reasoning controls still reach the provider when decoding omits them.
    #[test]
    fn rejects_preserved_reasoning_controls() -> TestResult {
        let capabilities = ModelCapabilities {
            reasoning: Some(false),
            ..Default::default()
        };
        for (format, body, pointer) in [
            (
                OpenAiChat,
                json!({"messages": [{"role": "user", "content": "hello"}], "reasoning": {"enabled": true}}),
                "/reasoning",
            ),
            (
                OpenAiChat,
                json!({"messages": [{"role": "user", "content": "hello"}], "reasoning_effort": 123}),
                "/reasoning_effort",
            ),
            (
                AnthropicMessages,
                json!({"messages": [{"role": "user", "content": "hello"}], "output_config": {"effort": 123}}),
                "/output_config/effort",
            ),
        ] {
            let request = assert_requires_capability(format, &body, capabilities, "reasoning")?;
            assert_eq!(
                encode_request(&request, format)?.pointer(pointer),
                body.pointer(pointer)
            );
        }
        Ok(())
    }

    // Decoded file-ID images and preserved computer screenshots both require vision.
    #[test]
    fn rejects_file_id_images_and_computer_screenshots() -> TestResult {
        let capabilities = ModelCapabilities {
            vision: Some(false),
            ..Default::default()
        };
        for body in [
            json!({"input": [{"role": "user", "content": [{"type": "input_image", "file_id": "file_1"}]}]}),
            json!({"input": [{"type": "computer_call_output", "call_id": "call_1", "output": {"type": "computer_screenshot", "image_url": "https://example.test/image.png"}}]}),
        ] {
            let request =
                assert_requires_capability(OpenAiResponses, &body, capabilities, "vision")?;
            assert_eq!(
                encode_request(&request, OpenAiResponses)?["input"],
                body["input"]
            );
        }
        Ok(())
    }

    // Allowing tool results must not hide unsupported images nested in their content.
    #[test]
    fn rejects_images_inside_tool_results_when_tools_are_allowed() -> TestResult {
        let body = json!({"messages": [{"role": "user", "content": [{
            "type": "tool_result", "tool_use_id": "call_1", "content": [{
                "type": "image", "source": {"type": "url", "url": "https://example.test/image.png"}
            }]
        }]}]});
        assert_requires_capability(
            AnthropicMessages,
            &body,
            ModelCapabilities {
                tool_calling: Some(true),
                vision: Some(false),
                ..Default::default()
            },
            "vision",
        )?;
        Ok(())
    }
}
