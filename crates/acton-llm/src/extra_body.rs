//! Provider-specific JSON fields added to a request.

use crate::LLMError;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::fmt;

/// Extra top-level request fields for any provider.
///
/// The client forwards each value unchanged, including nested objects, arrays
/// and JSON nulls. The server decides which extensions it accepts. Fields
/// managed by the typed request APIs are reserved even when omitted on the
/// wire, so an extension cannot inject tools or override the message history.
///
/// ```
/// use acton_llm::{ExtraBody, LLMError};
/// use serde_json::json;
///
/// # fn main() -> Result<(), LLMError> {
/// let fields = ExtraBody::try_from(json!({"lora": [{"id": 0, "scale": 1}]}))?;
/// assert_eq!(fields.as_object()["lora"][0]["scale"], 1);
/// assert!(ExtraBody::try_from(json!({"tools": []})).is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "Value")]
pub struct ExtraBody(Map<String, Value>);

impl ExtraBody {
    /// Returns the validated fields without exposing mutable access.
    #[must_use]
    pub fn as_object(&self) -> &Map<String, Value> {
        &self.0
    }

    /// Returns whether this object adds no fields.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Overlays top-level keys. An override replaces the entire value for
    /// its key, including any nested object or array.
    #[must_use]
    pub fn merge_with(&self, overrides: &Self) -> Self {
        let mut fields = self.0.clone();
        fields.extend(overrides.0.clone());
        Self(fields)
    }

    #[cfg(feature = "transport")]
    /// Takes a field out, for a client that writes it together with a
    /// setting of its own.
    #[cfg(feature = "transport")]
    pub(crate) fn remove(&mut self, key: &str) -> Option<Value> {
        self.0.remove(key)
    }

    pub(crate) fn for_request(&self, sampling: Option<&crate::SamplingParams>) -> Self {
        match sampling {
            Some(params) => self.merge_with(&params.extra_body),
            None => self.clone(),
        }
    }
}

// Extensions can contain prompt data or credentials.
impl fmt::Debug for ExtraBody {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExtraBody")
            .field("len", &self.0.len())
            .finish()
    }
}

impl TryFrom<Value> for ExtraBody {
    type Error = LLMError;

    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let Value::Object(fields) = value else {
            return Err(LLMError::invalid_config(
                "extra_body",
                "expected a JSON object",
            ));
        };
        // Reserve all typed keys from ChatCompletionRequest and MessagesRequest,
        // including optional ones. A request can fail over to another protocol.
        for key in fields.keys() {
            if matches!(
                key.as_str(),
                "model"
                    | "messages"
                    | "system"
                    | "max_tokens"
                    | "tools"
                    | "tool_choice"
                    | "stream"
                    | "stream_options"
                    | "temperature"
                    | "top_p"
                    | "top_k"
                    | "frequency_penalty"
                    | "presence_penalty"
                    | "seed"
                    | "stop"
                    | "stop_sequences"
                    | "response_format"
                    | "reasoning_effort"
            ) {
                return Err(LLMError::invalid_config(
                    "extra_body",
                    format!("'{key}' is a reserved request field"),
                ));
            }
        }
        Ok(Self(fields))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_nonobjects_and_reserved_fields_before_dispatch() {
        for value in [
            json!(null),
            json!(1),
            json!("text"),
            json!([{}]),
            json!(true),
        ] {
            let err = ExtraBody::try_from(value).unwrap_err();
            assert!(err.to_string().contains("JSON object"));
        }
        for key in [
            "messages",
            "system",
            "model",
            "max_tokens",
            "tools",
            "tool_choice",
            "stream",
            "stream_options",
            "response_format",
            "stop_sequences",
            "top_k",
            "reasoning_effort",
            "temperature",
            "frequency_penalty",
            "presence_penalty",
            "top_p",
            "seed",
            "stop",
        ] {
            let err = serde_json::from_value::<ExtraBody>(json!({key: null})).unwrap_err();
            assert!(err.to_string().contains(key));
        }
    }

    #[test]
    fn extension_values_round_trip_but_stay_out_of_debug_output() {
        let value = json!({"secret_name": [{"messages": "private value"}]});
        let fields = ExtraBody::try_from(value.clone()).unwrap();
        let debug = format!("{fields:?}");
        assert!(!debug.contains("secret_name"));
        assert!(!debug.contains("private value"));
        assert_eq!(serde_json::to_value(&fields).unwrap(), value);
        assert_eq!(serde_json::from_value::<ExtraBody>(value).unwrap(), fields);
    }
}
