//! Lists every key the configuration accepts, by asking its types.
//!
//! Test-only. A deserializer that has no data: for a struct it notes the
//! field names serde says the struct has, and answers each field with
//! itself, so the walk goes on into nested types. It sees the names a
//! file may use, renames included, because it is given the same list
//! serde matches a file's keys against. The list it returns is
//! what a test holds the rule in `project_config` against, so that a new
//! setting cannot be added without someone deciding whether a project may
//! set it.

use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use std::cell::RefCell;
use std::collections::BTreeSet;
use std::rc::Rc;

/// Every key path of `T`, with `*` where a table has names of the
/// person's own choosing.
///
/// A type may check what it is given and refuse the stand-in values (a
/// job that sets two things that cannot go together, say). The key that
/// was refused is then left out of the next walk, so that the keys after
/// it are still reached; its own keys were noted before it refused.
pub(crate) fn keys_of<T: serde::de::DeserializeOwned>() -> BTreeSet<String> {
    let found = Rc::new(RefCell::new(BTreeSet::new()));
    let skipped = Rc::new(RefCell::new(BTreeSet::new()));
    loop {
        let before = skipped.borrow().len();
        let walked = T::deserialize(Probe {
            path: Vec::new(),
            found: found.clone(),
            skipped: skipped.clone(),
        });
        if walked.is_ok() || skipped.borrow().len() == before {
            break;
        }
    }
    let found = found.borrow();
    // A table is known by its keys, not as a key of its own.
    found
        .iter()
        .filter(|key| {
            let below = format!("{key}.");
            !found.iter().any(|other| other.starts_with(&below))
        })
        .cloned()
        .collect()
}

#[derive(Clone)]
struct Probe {
    path: Vec<String>,
    found: Rc<RefCell<BTreeSet<String>>>,
    skipped: Rc<RefCell<BTreeSet<String>>>,
}

impl Probe {
    fn at(&self, key: &str) -> Self {
        let mut path = self.path.clone();
        path.push(key.to_string());
        Self {
            path,
            found: self.found.clone(),
            skipped: self.skipped.clone(),
        }
    }

    fn leaf(&self) {
        self.found.borrow_mut().insert(self.path.join("."));
    }

    fn is_skipped(&self, key: &str) -> bool {
        self.skipped.borrow().contains(&self.at(key).path.join("."))
    }
}

#[derive(Debug)]
struct Refused(String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

impl de::Error for Refused {
    fn custom<T: std::fmt::Display>(message: T) -> Self {
        Self(message.to_string())
    }
}

macro_rules! leaf {
    ($($method:ident => $visit:ident($value:expr)),* $(,)?) => {
        $(fn $method<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refused> {
            self.leaf();
            visitor.$visit($value)
        })*
    };
}

impl<'de> Deserializer<'de> for Probe {
    type Error = Refused;

    leaf! {
        deserialize_bool => visit_bool(true),
        deserialize_i8 => visit_i8(1),
        deserialize_i16 => visit_i16(1),
        deserialize_i32 => visit_i32(1),
        deserialize_i64 => visit_i64(1),
        deserialize_u8 => visit_u8(1),
        deserialize_u16 => visit_u16(1),
        deserialize_u32 => visit_u32(1),
        deserialize_u64 => visit_u64(1),
        deserialize_f32 => visit_f32(0.5),
        deserialize_f64 => visit_f64(0.5),
        deserialize_char => visit_char('x'),
        deserialize_str => visit_str("x"),
        deserialize_string => visit_str("x"),
        deserialize_bytes => visit_bytes(b"x"),
        deserialize_byte_buf => visit_bytes(b"x"),
        deserialize_identifier => visit_str("x"),
    }

    fn deserialize_unit<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refused> {
        self.leaf();
        visitor.visit_unit()
    }

    // A type that takes whatever it is given is a value of its own shape:
    // one key, as far as a rule about keys goes.
    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refused> {
        self.leaf();
        visitor.visit_map(Fields {
            probe: self,
            names: Vec::new(),
            next: None,
        })
    }

    fn deserialize_ignored_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refused> {
        self.leaf();
        visitor.visit_unit()
    }

    fn deserialize_option<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refused> {
        visitor.visit_some(self)
    }

    fn deserialize_unit_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> Result<V::Value, Refused> {
        self.leaf();
        visitor.visit_unit()
    }

    fn deserialize_newtype_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        visitor: V,
    ) -> Result<V::Value, Refused> {
        visitor.visit_newtype_struct(self)
    }

    // A list is one key: the rule looks at its items together.
    fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refused> {
        self.leaf();
        visitor.visit_seq(Nothing)
    }

    fn deserialize_tuple<V: Visitor<'de>>(self, _: usize, visitor: V) -> Result<V::Value, Refused> {
        self.deserialize_seq(visitor)
    }

    fn deserialize_tuple_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        _: usize,
        visitor: V,
    ) -> Result<V::Value, Refused> {
        self.deserialize_seq(visitor)
    }

    // A table with names the person chooses.
    fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Refused> {
        visitor.visit_map(Fields {
            probe: self,
            names: vec!["*"],
            next: None,
        })
    }

    fn deserialize_struct<V: Visitor<'de>>(
        self,
        _: &'static str,
        fields: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Refused> {
        // Noted before any value is asked for, so a field whose type
        // refuses its stand-in value does not hide the ones after it.
        for field in fields {
            self.at(field).leaf();
        }
        visitor.visit_map(Fields {
            probe: self,
            names: fields.iter().rev().copied().collect(),
            next: None,
        })
    }

    fn deserialize_enum<V: Visitor<'de>>(
        self,
        _: &'static str,
        variants: &'static [&'static str],
        visitor: V,
    ) -> Result<V::Value, Refused> {
        // A choice between names is one key.
        self.leaf();
        let first = variants.first().copied().unwrap_or("x");
        visitor.visit_enum(de::value::StrDeserializer::<Refused>::new(first))
    }
}

struct Nothing;

impl<'de> SeqAccess<'de> for Nothing {
    type Error = Refused;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        _: T,
    ) -> Result<Option<T::Value>, Refused> {
        Ok(None)
    }
}

struct Fields {
    probe: Probe,
    names: Vec<&'static str>,
    next: Option<&'static str>,
}

impl<'de> MapAccess<'de> for Fields {
    type Error = Refused;

    fn next_key_seed<K: DeserializeSeed<'de>>(
        &mut self,
        seed: K,
    ) -> Result<Option<K::Value>, Refused> {
        let name = loop {
            let Some(name) = self.names.pop() else {
                return Ok(None);
            };
            if !self.probe.is_skipped(name) {
                break name;
            }
        };
        self.next = Some(name);
        seed.deserialize(de::value::StrDeserializer::new(name))
            .map(Some)
    }

    fn next_value_seed<S: DeserializeSeed<'de>>(&mut self, seed: S) -> Result<S::Value, Refused> {
        let name = self.next.take().unwrap_or("?");
        let probe = self.probe.at(name);
        let before = probe.skipped.borrow().len();
        let value = seed.deserialize(probe.clone());
        // The deepest key that refused is the one to leave out next time.
        if value.is_err() && probe.skipped.borrow().len() == before {
            probe.skipped.borrow_mut().insert(probe.path.join("."));
        }
        value
    }
}
