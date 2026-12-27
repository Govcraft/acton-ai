//! A JSON Schema in the form Anthropic's structured outputs accept.
//!
//! The service holds an answer to a schema, but takes only a part of JSON
//! Schema and refuses a request with anything else in it. See
//! [schema rules](https://platform.claude.com/docs/en/build-with-claude/structured-outputs/schema-rules).
//!
//! So a schema is written the way it takes them:
//!
//! - What only narrows a value, such as `minimum`, goes into the
//!   description, where Claude reads it. The service does not check it, so
//!   whoever asked has to check the answer against the schema they have.
//! - Local references are written out, `oneOf` becomes `anyOf`, a list of
//!   types becomes one branch for each, and every object is closed.
//! - Where the service could only return less than the schema asks for,
//!   there is no such form. A map with free keys is one case, a type that
//!   holds itself another.

use serde_json::{json, Map, Value};

/// How many schemas one schema may hold once its references are written
/// out. Far more than the service compiles.
const MOST_SCHEMAS: usize = 2_000;

/// The formats the service holds a string to.
const STRING_FORMATS: [&str; 10] = [
    "date-time",
    "time",
    "date",
    "duration",
    "email",
    "hostname",
    "uri",
    "ipv4",
    "ipv6",
    "uuid",
];

/// The keywords that only narrow a value, which are told to Claude in words.
const NARROWING: [&str; 22] = [
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minItems",
    "maxItems",
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
    "minProperties",
    "maxProperties",
    "propertyNames",
    "dependentRequired",
    "if",
    "then",
    "else",
];

/// `schema` as the service takes it. `None` when it has no such form.
pub(super) fn accepted(schema: &Value) -> Option<Value> {
    Writer {
        root: schema,
        open: Vec::new(),
        written: 0,
    }
    .write(schema)
}

struct Writer<'a> {
    root: &'a Value,
    /// The references being written out. One inside itself has no end.
    open: Vec<&'a str>,
    written: usize,
}

impl<'a> Writer<'a> {
    fn write(&mut self, schema: &'a Value) -> Option<Value> {
        self.written += 1;
        if self.written > MOST_SCHEMAS {
            return None;
        }
        // `true` allows any value at all, which cannot be asked for.
        let schema = schema.as_object()?;
        let mut out = if let Some(reference) = schema.get("$ref") {
            self.reference(reference.as_str()?)?
        } else if let Some(branches) = schema.get("anyOf").or_else(|| schema.get("oneOf")) {
            self.branches(schema, branches.as_array()?)?
        } else if let Some(all) = schema.get("allOf") {
            match all.as_array()?.as_slice() {
                [only] if stands_alone(schema) => object(self.write(only)?)?,
                _ => return None,
            }
        } else if let Some(values) = schema.get("enum") {
            one_of(values.as_array()?)?
        } else if let Some(value) = schema.get("const") {
            one_of(std::slice::from_ref(value))?
        } else {
            self.typed(schema)?
        };
        describe(&mut out, schema);
        Some(Value::Object(out))
    }

    fn reference(&mut self, reference: &'a str) -> Option<Map<String, Value>> {
        if self.open.contains(&reference) {
            return None;
        }
        let target = self.root.pointer(reference.strip_prefix('#')?)?;
        self.open.push(reference);
        let written = self.write(target);
        self.open.pop();
        object(written?)
    }

    fn branches(
        &mut self,
        schema: &Map<String, Value>,
        branches: &'a [Value],
    ) -> Option<Map<String, Value>> {
        // The service takes nothing beside the branches. Fields that stand
        // there would be lost without a word.
        if !stands_alone(schema) {
            return None;
        }
        let branches: Option<Vec<Value>> =
            branches.iter().map(|branch| self.write(branch)).collect();
        object(json!({ "anyOf": branches? }))
    }

    fn typed(&mut self, schema: &'a Map<String, Value>) -> Option<Map<String, Value>> {
        match schema.get("type") {
            Some(Value::String(kind)) => self.of_type(kind, schema),
            Some(Value::Array(kinds)) => match kinds.as_slice() {
                [only] => self.of_type(only.as_str()?, schema),
                kinds => {
                    let branches: Option<Vec<Value>> = kinds
                        .iter()
                        .map(|kind| self.of_type(kind.as_str()?, schema).map(Value::Object))
                        .collect();
                    object(json!({ "anyOf": branches? }))
                }
            },
            Some(_) => None,
            None if schema.contains_key("properties") => self.of_type("object", schema),
            None if schema.contains_key("items") => self.of_type("array", schema),
            None => None,
        }
    }

    fn of_type(
        &mut self,
        kind: &str,
        schema: &'a Map<String, Value>,
    ) -> Option<Map<String, Value>> {
        let mut out = Map::new();
        out.insert("type".to_string(), json!(kind));
        match kind {
            "object" => {
                let open_to_more = match schema.get("additionalProperties") {
                    None | Some(Value::Bool(_)) => false,
                    Some(_) => true,
                };
                if open_to_more || schema.contains_key("patternProperties") {
                    return None;
                }
                // Without any properties named, only `{}` could come back.
                let mut properties = Map::new();
                for (name, property) in schema.get("properties")?.as_object()? {
                    properties.insert(name.clone(), self.write(property)?);
                }
                out.insert("properties".to_string(), Value::Object(properties));
                if let Some(required) = schema.get("required") {
                    out.insert("required".to_string(), required.clone());
                }
                out.insert("additionalProperties".to_string(), json!(false));
            }
            "array" => {
                if schema.contains_key("prefixItems") {
                    return None;
                }
                let items = self.write(schema.get("items")?)?;
                out.insert("items".to_string(), items);
                if let Some(least) = schema.get("minItems").and_then(Value::as_u64) {
                    out.insert("minItems".to_string(), json!(least.min(1)));
                }
            }
            "string" => {
                if let Some(format) = schema
                    .get("format")
                    .filter(|format| format.as_str().is_some_and(is_checked))
                {
                    out.insert("format".to_string(), format.clone());
                }
            }
            "number" | "integer" | "boolean" | "null" => {}
            _ => return None,
        }
        Some(out)
    }
}

fn is_checked(format: &str) -> bool {
    STRING_FORMATS.contains(&format)
}

/// Whether `schema` says nothing of a value beside its branches. A `type`
/// may stand there, since each branch has its own.
fn stands_alone(schema: &Map<String, Value>) -> bool {
    !["properties", "required", "additionalProperties", "items"]
        .iter()
        .any(|keyword| schema.contains_key(*keyword))
        && ["anyOf", "oneOf", "allOf", "enum", "const"]
            .iter()
            .filter(|keyword| schema.contains_key(**keyword))
            .count()
            == 1
}

/// One of a few plain values. `null` among them gets a branch of its own.
fn one_of(values: &[Value]) -> Option<Map<String, Value>> {
    let plain = |value: &Value| !value.is_object() && !value.is_array();
    if values.is_empty() || !values.iter().all(plain) {
        return None;
    }
    let (null, others): (Vec<&Value>, Vec<&Value>) =
        values.iter().partition(|value| value.is_null());
    let kind = |is: fn(&Value) -> bool| others.iter().all(|value| is(value));
    let kind = match () {
        () if others.is_empty() => return object(json!({ "type": "null" })),
        () if kind(Value::is_string) => Some("string"),
        () if kind(Value::is_boolean) => Some("boolean"),
        () if kind(|value| value.is_i64() || value.is_u64()) => Some("integer"),
        () if kind(Value::is_number) => Some("number"),
        () => None,
    };
    let mut listed = Map::new();
    if let Some(kind) = kind {
        listed.insert("type".to_string(), json!(kind));
    }
    listed.insert("enum".to_string(), json!(others));
    if null.is_empty() {
        Some(listed)
    } else {
        object(json!({ "anyOf": [listed, { "type": "null" }] }))
    }
}

/// Carries over the title and the description, with what the service does
/// not check added in words.
fn describe(out: &mut Map<String, Value>, schema: &Map<String, Value>) {
    if let Some(title) = schema.get("title").filter(|title| title.is_string()) {
        out.insert("title".to_string(), title.clone());
    }
    let kept = |keyword: &str| match schema.get(keyword) {
        // A number's format names a width, which `minimum` and `maximum`
        // say better.
        Some(Value::String(format)) if keyword == "format" => {
            is_checked(format) || schema.get("type") != Some(&json!("string"))
        }
        given => given.is_some() && given == out.get(keyword),
    };
    let told: Map<String, Value> = NARROWING
        .into_iter()
        .chain(["not"])
        .filter(|keyword| !kept(keyword))
        .filter_map(|keyword| Some((keyword.to_string(), schema.get(keyword)?.clone())))
        .collect();
    let mut said = schema
        .get("description")
        .or_else(|| out.get("description"))
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if !told.is_empty() {
        if !said.is_empty() {
            said.push(' ');
        }
        said.push_str(&format!("Must satisfy {}.", Value::Object(told)));
    }
    if !said.is_empty() {
        out.insert("description".to_string(), Value::String(said));
    }
}

fn object(value: Value) -> Option<Map<String, Value>> {
    match value {
        Value::Object(map) => Some(map),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_service_does_not_check_is_told_in_the_description() {
        let written = accepted(&json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "Invoice",
            "type": "object",
            "properties": {
                "cents": {"type": "integer", "format": "uint64", "minimum": 0,
                          "description": "The total."},
                "code": {"type": "string", "pattern": "^\\d+$", "maxLength": 8},
                "due": {"type": "string", "format": "date"},
                "site": {"type": "string", "format": "iri"},
                "lines": {"type": "array", "minItems": 2, "items": {"type": "string"}},
                "tags": {"type": "array", "minItems": 1, "items": {"type": "string"}},
            },
            "required": ["cents", "lines"],
        }));
        assert_eq!(
            written,
            Some(json!({
                "title": "Invoice",
                "type": "object",
                "properties": {
                    "cents": {"type": "integer",
                              "description": "The total. Must satisfy {\"minimum\":0}."},
                    "code": {"type": "string",
                             "description":
                                "Must satisfy {\"maxLength\":8,\"pattern\":\"^\\\\d+$\"}."},
                    "due": {"type": "string", "format": "date"},
                    "site": {"type": "string",
                             "description": "Must satisfy {\"format\":\"iri\"}."},
                    "lines": {"type": "array", "minItems": 1, "items": {"type": "string"},
                              "description": "Must satisfy {\"minItems\":2}."},
                    "tags": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                },
                "required": ["cents", "lines"],
                "additionalProperties": false,
            }))
        );
    }

    #[test]
    fn a_choice_becomes_branches_with_nothing_beside_them() {
        assert_eq!(
            accepted(&json!({"type": ["string", "null"], "description": "A note."})),
            Some(json!({
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "description": "A note.",
            }))
        );
        assert_eq!(
            accepted(&json!({"type": ["string", "null"], "enum": ["a", "b", null]})),
            Some(json!({"anyOf": [{"type": "string", "enum": ["a", "b"]}, {"type": "null"}]}))
        );
        assert_eq!(
            accepted(&json!({"type": "object", "oneOf": [
                {"type": "string", "const": "none"},
                {"type": "object", "properties": {"n": {"type": "number"}}},
            ]})),
            Some(json!({"anyOf": [
                {"type": "string", "enum": ["none"]},
                {"type": "object", "properties": {"n": {"type": "number"}},
                 "additionalProperties": false},
            ]}))
        );
    }

    #[test]
    fn a_local_reference_is_written_out() {
        let written = accepted(&json!({
            "type": "object",
            "properties": {
                "home": {"$ref": "#/$defs/Place", "description": "Where they live."},
                "work": {"allOf": [{"$ref": "#/$defs/Place"}]},
            },
            "$defs": {"Place": {"type": "string", "description": "A place."}},
        }))
        .expect("it has a form");
        assert_eq!(
            written["properties"],
            json!({
                "home": {"type": "string", "description": "Where they live."},
                "work": {"type": "string", "description": "A place."},
            })
        );
        assert!(written.get("$defs").is_none());
    }

    #[test]
    fn a_schema_the_service_would_return_less_for_has_no_form() {
        let field = |schema: Value| json!({"type": "object", "properties": {"f": schema}});
        for schema in [
            // Any value at all.
            json!(true),
            field(json!(true)),
            field(json!({"description": "Anything."})),
            // Free keys.
            field(json!({"type": "object"})),
            field(json!({"type": "object", "additionalProperties": {"type": "string"}})),
            json!({"type": "object", "properties": {}, "patternProperties": {"^x": {}}}),
            // Lists without a type for what they hold.
            field(json!({"type": "array"})),
            field(json!({"type": "array", "prefixItems": [{"type": "string"}]})),
            // Fields beside branches, and more than one part.
            json!({"properties": {"a": {"type": "string"}}, "anyOf": [{"type": "null"}]}),
            json!({"allOf": [{"type": "string"}, {"type": "null"}]}),
            field(json!({"enum": [{"a": 1}]})),
            // Itself, and somewhere else.
            field(json!({"$ref": "#"})),
            field(json!({"$ref": "https://example.com/schema"})),
        ] {
            assert_eq!(accepted(&schema), None, "{schema}");
        }
    }

    #[test]
    fn references_that_double_at_every_step_are_given_up_on() {
        let mut parts = Map::new();
        for step in 0..40 {
            let next = json!({"$ref": format!("#/$defs/s{}", step + 1)});
            parts.insert(
                format!("s{step}"),
                json!({"type": "object", "properties": {"a": next, "b": next}}),
            );
        }
        parts.insert("s40".to_string(), json!({"type": "string"}));
        assert_eq!(
            accepted(&json!({"$ref": "#/$defs/s0", "$defs": parts})),
            None
        );
    }
}
