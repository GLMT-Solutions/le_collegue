use inferum::blocking::Client;
use inferum::{Error, Message, ToolChoice};

use crate::{Answer, Llm, LlmError, Request, ToolCall};

/// Any provider of [`inferum`], without any memory of the previous requests.
impl Llm for Client {
    fn call_tool(&mut self, request: &Request) -> Result<Answer, LlmError> {
        let message = Message::with_images(&request.user, request.images.clone());
        let mut asked = inferum::Request::new()
            .system(&request.system)
            .message(message)
            .tool_choice(ToolChoice::Required)
            .one_tool_at_a_time();
        for tool in &request.tools {
            asked = asked.tool(inferum::Tool::new(
                &tool.name,
                &tool.description,
                tool.parameters.clone(),
            ));
        }

        match self.send(&asked) {
            Ok(response) => Ok(Answer {
                call: match response.message.tool_calls() {
                    [call, ..] => Ok(ToolCall {
                        name: call.name.clone(),
                        arguments: call.arguments.clone(),
                    }),
                    // Being told to is not enough for all models.
                    [] => Err(LlmError::InvalidResponse(format!(
                        "no tool was called: {}",
                        response.stop
                    ))),
                },
                usage: response.usage,
            }),
            Err(Error::InvalidResponse { reason, usage }) => Ok(Answer {
                call: Err(LlmError::InvalidResponse(reason)),
                usage,
            }),
            Err(Error::Status { status, body, .. }) => Err(LlmError::Status { status, body }),
            Err(Error::Transport(error)) => Err(LlmError::Transport(error)),
            Err(error) => Err(LlmError::Transport(error.into())),
        }
    }
}
