//! SEP-2243 routing for the four named Events methods. rmcp fills in
//! Mcp-Method and MCP-Protocol-Version but cannot infer a custom method's name.
use super::{EventDescriptor, EventError};
use base64::{prelude::BASE64_STANDARD, Engine};
use reqwest::header::{HeaderName, HeaderValue};
use serde_json::{Map, Value};
use std::collections::HashMap;

#[derive(Clone)]
pub(super) struct RoutingHeaders(pub HashMap<HeaderName, HeaderValue>);

fn encode(raw: &str) -> Result<HeaderValue, EventError> {
    let sentinel = raw.starts_with("=?base64?") && raw.ends_with("?=");
    let plain = raw.trim() == raw && raw.bytes().all(|b| (32..=126).contains(&b));
    let mut value = if plain && !sentinel {
        HeaderValue::from_str(raw)
    } else {
        HeaderValue::from_str(&format!("=?base64?{}?=", BASE64_STANDARD.encode(raw)))
    }
    .map_err(|_| EventError::InvalidParams)?;
    value.set_sensitive(true);
    Ok(value)
}

// Validate the whole schema even when the caller omitted an optional field.
// Only properties chains can route. Values such as examples are not schemas.
fn visit(
    schema: &Map<String, Value>,
    arguments: Option<&Map<String, Value>>,
    allowed: bool,
    headers: &mut HashMap<HeaderName, Option<HeaderValue>>,
) -> Result<(), EventError> {
    let invalid = EventError::InvalidResponse;
    for (key, value) in schema {
        match key.as_str() {
            "default" | "examples" | "enum" | "const" | "dependentRequired" => {}
            "x-mcp-header" if !allowed => return Err(invalid),
            "properties" => {
                let Some(properties) = value.as_object() else {
                    continue;
                };
                for (field, property) in properties {
                    let Some(child) = property.as_object() else {
                        continue;
                    };
                    let argument = arguments.and_then(|a| a.get(field));
                    if let Some(label) = child.get("x-mcp-header") {
                        let label = label.as_str().filter(|s| !s.is_empty()).ok_or(invalid)?;
                        let name = HeaderName::from_bytes(format!("mcp-param-{label}").as_bytes())
                            .map_err(|_| invalid)?;
                        let kind = child.get("type").and_then(Value::as_str);
                        if !allowed || !matches!(kind, Some("string" | "boolean" | "integer")) {
                            return Err(invalid);
                        }
                        let value = match (kind, argument) {
                            (_, None) => None,
                            (Some("string"), Some(Value::String(s))) => Some(encode(s)?),
                            (Some("boolean"), Some(Value::Bool(b))) => {
                                Some(encode(&b.to_string())?)
                            }
                            (Some("integer"), Some(Value::Number(n)))
                                if n.is_i64() || n.is_u64() =>
                            {
                                Some(encode(&n.to_string())?)
                            }
                            _ => return Err(EventError::InvalidParams),
                        };
                        if headers.insert(name, value).is_some() {
                            return Err(invalid);
                        }
                    }
                    visit(child, argument.and_then(Value::as_object), allowed, headers)?;
                }
            }
            _ => {
                if let Some(obj) = value.as_object() {
                    visit(obj, None, false, headers)?;
                }
                if let Some(entries) = value.as_array() {
                    for obj in entries.iter().filter_map(Value::as_object) {
                        visit(obj, None, false, headers)?;
                    }
                }
            }
        }
    }
    Ok(())
}

impl EventDescriptor {
    pub(super) fn headers(
        &self,
        args: Option<&Map<String, Value>>,
    ) -> Result<RoutingHeaders, EventError> {
        if self.input_schema.contains_key("x-mcp-header") {
            return Err(EventError::InvalidResponse);
        }
        let mut values = HashMap::new();
        visit(&self.input_schema, args, true, &mut values)?;
        let mut headers =
            HashMap::from([(HeaderName::from_static("mcp-name"), encode(&self.name)?)]);
        headers.extend(
            values
                .into_iter()
                .filter_map(|(name, value)| Some((name, value?))),
        );
        Ok(RoutingHeaders(headers))
    }
}
