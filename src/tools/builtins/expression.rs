//! Arithmetic evaluator behind the `calculate` tool.
//!
//! [`evaluate`] is a pure function from text and variable bindings to an
//! `f64`. An expression can only compute: it cannot assign, loop, print, or
//! reach anything outside its arguments. Length and nesting are bounded, so a
//! hostile expression cannot exhaust the stack.
//!
//! # Grammar
//!
//! Operators, tightest first. Each has its own level, so `%` binds before `/`
//! and `/` before `*`:
//!
//! | Operators | Meaning | Grouping |
//! |---|---|---|
//! | `+x` `-x` `!x` | sign, logical not | prefix |
//! | `^` | power | right |
//! | `%` | remainder | left |
//! | `/` | quotient | left |
//! | `*` | product | right |
//! | `-` | difference | left |
//! | `+` | sum | right |
//! | `<` `<=` `>` `>=` `==` `!=` | comparison, yielding `1` or `0` | left |
//! | `&&` `and` | the left operand if zero, else the right | left |
//! | `\|\|` `or` | the left operand if nonzero, else the right | left |
//!
//! A sign binds to its operand before `^` does, so `-2^2` is `4`. Write
//! `-(2^2)` for the other reading.
//!
//! Numbers accept a decimal point, an exponent, or one of the suffixes
//! `k`/`K`, `M`, `G`, `T`, `m`, `u`/`µ`, `n`, `p`. `inf` and `NaN` are
//! constants. `()` and `[]` are interchangeable, as are `,` and `;` between
//! arguments.

use std::collections::BTreeMap;
use std::f64::consts;
use std::fmt;

/// Longest accepted expression, in bytes.
const MAX_LENGTH: usize = 4096;

/// Deepest accepted nesting of parentheses, prefixes, and calls.
const MAX_DEPTH: usize = 32;

/// Two values this close compare equal, which absorbs rounding noise such as
/// `0.1 + 0.2 == 0.3`.
const TOLERANCE: f64 = 8.0 * f64::EPSILON;

/// Every built-in function, for telling a misspelled name from a wrong
/// argument count.
const FUNCTIONS: [&str; 23] = [
    "abs", "acos", "acosh", "asin", "asinh", "atan", "atanh", "ceil", "cos", "cosh", "e", "floor",
    "int", "log", "max", "min", "pi", "round", "sign", "sin", "sinh", "tan", "tanh",
];

/// Why an expression could not be evaluated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ExpressionError {
    /// The text exceeds [`MAX_LENGTH`].
    TooLong,
    /// The nesting exceeds [`MAX_DEPTH`].
    TooDeep,
    /// A number, name, or parenthesis was needed. Holds what was there.
    ExpectedValue(String),
    /// A specific character was needed.
    Expected {
        /// The characters that would have been accepted.
        wanted: &'static str,
        /// What was there instead.
        found: String,
    },
    /// The expression ended, but text remains.
    TrailingInput(String),
    /// Digits that do not form a number.
    InvalidNumber(String),
    /// A name with no binding.
    UnknownVariable(String),
    /// A call to something that is not a function.
    UnknownFunction(String),
    /// A function called with the wrong number of arguments.
    WrongArguments(String),
}

impl fmt::Display for ExpressionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLong => write!(f, "expression exceeds {MAX_LENGTH} bytes"),
            Self::TooDeep => write!(f, "expression nests deeper than {MAX_DEPTH} levels"),
            Self::ExpectedValue(found) => write!(f, "expected a value, found {found}"),
            Self::Expected { wanted, found } => write!(f, "expected {wanted}, found {found}"),
            Self::TrailingInput(rest) => write!(f, "unexpected input at '{rest}'"),
            Self::InvalidNumber(text) => write!(f, "'{text}' is not a number"),
            Self::UnknownVariable(name) => write!(f, "undefined variable '{name}'"),
            Self::UnknownFunction(name) => write!(f, "unknown function '{name}'"),
            Self::WrongArguments(name) => {
                write!(f, "wrong number of arguments for function '{name}'")
            }
        }
    }
}

impl std::error::Error for ExpressionError {}

/// Evaluates `source`, resolving bare names through `variables`.
///
/// # Errors
///
/// Returns an [`ExpressionError`] when the text is malformed, exceeds a limit,
/// or uses an undefined name. Arithmetic itself never fails: dividing by zero
/// yields an infinity or NaN, as IEEE 754 defines.
pub(super) fn evaluate(
    source: &str,
    variables: &BTreeMap<String, f64>,
) -> Result<f64, ExpressionError> {
    if source.len() > MAX_LENGTH {
        return Err(ExpressionError::TooLong);
    }
    let mut parser = Parser {
        rest: source,
        variables,
    };
    let value = parser.expression(0)?;
    parser.skip_spaces();
    if parser.rest.is_empty() {
        Ok(value)
    } else {
        Err(ExpressionError::TrailingInput(parser.rest.to_string()))
    }
}

/// A binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Operator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder,
    Power,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
    Equal,
    NotEqual,
    And,
    Or,
}

impl Operator {
    /// Spellings in match order: a longer symbol precedes its own prefix.
    const SYMBOLS: [(&'static str, Self); 16] = [
        ("<=", Self::LessOrEqual),
        (">=", Self::GreaterOrEqual),
        ("==", Self::Equal),
        ("!=", Self::NotEqual),
        ("&&", Self::And),
        ("and", Self::And),
        ("||", Self::Or),
        ("or", Self::Or),
        ("<", Self::Less),
        (">", Self::Greater),
        ("+", Self::Add),
        ("-", Self::Subtract),
        ("*", Self::Multiply),
        ("/", Self::Divide),
        ("%", Self::Remainder),
        ("^", Self::Power),
    ];

    fn apply(self, left: f64, right: f64) -> f64 {
        match self {
            Self::Add => left + right,
            Self::Subtract => left - right,
            Self::Multiply => left * right,
            Self::Divide => left / right,
            Self::Remainder => left % right,
            Self::Power => left.powf(right),
            Self::Less => truth(left < right),
            Self::LessOrEqual => truth(left <= right),
            Self::Greater => truth(left > right),
            Self::GreaterOrEqual => truth(left >= right),
            Self::Equal => truth(nearly_equal(left, right)),
            Self::NotEqual => truth(clearly_different(left, right)),
            Self::And if nearly_equal(left, 0.0) => left,
            Self::Or if clearly_different(left, 0.0) => left,
            Self::And | Self::Or => right,
        }
    }
}

/// Which end of a run of equal-precedence operators is applied first.
#[derive(Debug, Clone, Copy)]
enum Grouping {
    Left,
    Right,
}

/// Precedence levels, tightest first.
const LEVELS: [(Grouping, &[Operator]); 9] = [
    (Grouping::Right, &[Operator::Power]),
    (Grouping::Left, &[Operator::Remainder]),
    (Grouping::Left, &[Operator::Divide]),
    (Grouping::Right, &[Operator::Multiply]),
    (Grouping::Left, &[Operator::Subtract]),
    (Grouping::Right, &[Operator::Add]),
    (
        Grouping::Left,
        &[
            Operator::Less,
            Operator::LessOrEqual,
            Operator::Greater,
            Operator::GreaterOrEqual,
            Operator::Equal,
            Operator::NotEqual,
        ],
    ),
    (Grouping::Left, &[Operator::And]),
    (Grouping::Left, &[Operator::Or]),
];

/// Applies every operator in precedence order.
///
/// `tail` pairs each operator with the operand to its right.
fn reduce(first: f64, mut tail: Vec<(Operator, f64)>) -> f64 {
    let mut first = first;
    for (grouping, operators) in LEVELS {
        match grouping {
            Grouping::Left => {
                let mut index = 0;
                while index < tail.len() {
                    if operators.contains(&tail[index].0) {
                        apply_at(&mut first, &mut tail, index);
                    } else {
                        index += 1;
                    }
                }
            }
            Grouping::Right => {
                for index in (0..tail.len()).rev() {
                    if operators.contains(&tail[index].0) {
                        apply_at(&mut first, &mut tail, index);
                    }
                }
            }
        }
    }
    first
}

/// Folds the operator at `index` into the operand on its left.
fn apply_at(first: &mut f64, tail: &mut Vec<(Operator, f64)>, index: usize) {
    let (operator, right) = tail.remove(index);
    let left = match index.checked_sub(1) {
        Some(previous) => &mut tail[previous].1,
        None => first,
    };
    *left = operator.apply(*left, right);
}

/// Recursive-descent parser that evaluates as it reads.
struct Parser<'a> {
    /// Input not yet consumed.
    rest: &'a str,
    variables: &'a BTreeMap<String, f64>,
}

impl<'a> Parser<'a> {
    fn expression(&mut self, depth: usize) -> Result<f64, ExpressionError> {
        let first = self.value(depth)?;
        let mut tail = Vec::new();
        while let Some(operator) = self.operator() {
            tail.push((operator, self.value(depth)?));
        }
        Ok(reduce(first, tail))
    }

    fn operator(&mut self) -> Option<Operator> {
        self.skip_spaces();
        Operator::SYMBOLS
            .into_iter()
            .find_map(|(symbol, operator)| self.eat(symbol).then_some(operator))
    }

    fn value(&mut self, depth: usize) -> Result<f64, ExpressionError> {
        if depth > MAX_DEPTH {
            return Err(ExpressionError::TooDeep);
        }
        self.skip_spaces();
        if self
            .rest
            .starts_with(|c: char| c.is_ascii_digit() || c == '.')
        {
            return self.number();
        }
        if self.eat("+") {
            return self.value(depth + 1);
        }
        if self.eat("-") {
            return Ok(-self.value(depth + 1)?);
        }
        if self.eat("!") {
            return Ok(truth(nearly_equal(self.value(depth + 1)?, 0.0)));
        }
        if let Some(close) = self.open_group() {
            let value = self.expression(depth + 1)?;
            self.skip_spaces();
            return if self.eat(close) {
                Ok(value)
            } else {
                Err(self.expected(close))
            };
        }
        self.named(depth)
    }

    /// Reads a number with an optional exponent or magnitude suffix.
    fn number(&mut self) -> Result<f64, ExpressionError> {
        let mut sign_allowed = false;
        let mut has_exponent = false;
        let length = self
            .rest
            .find(|c: char| {
                let accepted = match c {
                    '0'..='9' | '.' => true,
                    'e' | 'E' => {
                        has_exponent = true;
                        true
                    }
                    '+' | '-' => sign_allowed,
                    _ => false,
                };
                sign_allowed = matches!(c, 'e' | 'E');
                !accepted
            })
            .unwrap_or(self.rest.len());
        let digits = self.take(length);
        let text = match self.magnitude().filter(|_| !has_exponent) {
            Some((suffix, exponent)) => {
                self.take(suffix);
                format!("{digits}e{exponent}")
            }
            None => digits.to_string(),
        };
        text.parse()
            .map_err(|_| ExpressionError::InvalidNumber(text))
    }

    /// The byte length and power of ten of a magnitude suffix, if one is next.
    fn magnitude(&self) -> Option<(usize, i32)> {
        let suffix = self.rest.chars().next()?;
        let exponent = match suffix {
            'T' => 12,
            'G' => 9,
            'M' => 6,
            'k' | 'K' => 3,
            'm' => -3,
            'u' | 'µ' => -6,
            'n' => -9,
            'p' => -12,
            _ => return None,
        };
        Some((suffix.len_utf8(), exponent))
    }

    /// Reads a constant, a variable, or a function call.
    fn named(&mut self, depth: usize) -> Result<f64, ExpressionError> {
        if !self
            .rest
            .starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        {
            return Err(ExpressionError::ExpectedValue(self.found()));
        }
        let length = self
            .rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(self.rest.len());
        let name = self.take(length);
        self.skip_spaces();
        if let Some(close) = self.open_group() {
            let arguments = self.arguments(close, depth)?;
            return call(name, &arguments);
        }
        match name {
            "inf" => Ok(f64::INFINITY),
            "NaN" => Ok(f64::NAN),
            _ => self
                .variables
                .get(name)
                .copied()
                .ok_or_else(|| ExpressionError::UnknownVariable(name.to_string())),
        }
    }

    /// Reads call arguments up to and including `close`.
    fn arguments(
        &mut self,
        close: &'static str,
        depth: usize,
    ) -> Result<Vec<f64>, ExpressionError> {
        let mut arguments = Vec::new();
        loop {
            self.skip_spaces();
            if self.eat(close) {
                return Ok(arguments);
            }
            if !arguments.is_empty() && !self.eat(",") && !self.eat(";") {
                return Err(self.expected(close));
            }
            arguments.push(self.expression(depth + 1)?);
        }
    }

    /// Consumes an opening bracket and returns the one that closes it.
    fn open_group(&mut self) -> Option<&'static str> {
        if self.eat("(") {
            Some(")")
        } else if self.eat("[") {
            Some("]")
        } else {
            None
        }
    }

    fn eat(&mut self, token: &str) -> bool {
        match self.rest.strip_prefix(token) {
            Some(rest) => {
                self.rest = rest;
                true
            }
            None => false,
        }
    }

    /// Consumes `length` bytes, which must end on a character boundary.
    fn take(&mut self, length: usize) -> &'a str {
        let (taken, rest) = self.rest.split_at(length);
        self.rest = rest;
        taken
    }

    fn skip_spaces(&mut self) {
        self.rest = self.rest.trim_start_matches([' ', '\t', '\r', '\n']);
    }

    fn expected(&self, wanted: &'static str) -> ExpressionError {
        ExpressionError::Expected {
            wanted,
            found: self.found(),
        }
    }

    /// Describes the next character for an error message.
    fn found(&self) -> String {
        self.rest
            .chars()
            .next()
            .map_or_else(|| "end of input".to_string(), |c| format!("'{c}'"))
    }
}

/// Calls a built-in function.
fn call(name: &str, arguments: &[f64]) -> Result<f64, ExpressionError> {
    let value = match (name, arguments) {
        ("pi", []) => consts::PI,
        ("e", []) => consts::E,
        ("abs", [x]) => x.abs(),
        ("sign", [x]) => x.signum(),
        ("int", [x]) => x.trunc(),
        ("ceil", [x]) => x.ceil(),
        ("floor", [x]) => x.floor(),
        ("round", [x]) => x.round(),
        ("round", [step, x]) => (x / step).round() * step,
        ("log", [x]) => x.log10(),
        ("log", [base, x]) => logarithm(*base, *x),
        ("min", [first, rest @ ..]) => extreme(*first, rest, f64::min),
        ("max", [first, rest @ ..]) => extreme(*first, rest, f64::max),
        ("sin", [x]) => x.sin(),
        ("cos", [x]) => x.cos(),
        ("tan", [x]) => x.tan(),
        ("asin", [x]) => x.asin(),
        ("acos", [x]) => x.acos(),
        ("atan", [x]) => x.atan(),
        ("sinh", [x]) => x.sinh(),
        ("cosh", [x]) => x.cosh(),
        ("tanh", [x]) => x.tanh(),
        ("asinh", [x]) => x.asinh(),
        ("acosh", [x]) => x.acosh(),
        ("atanh", [x]) => x.atanh(),
        _ if FUNCTIONS.contains(&name) => {
            return Err(ExpressionError::WrongArguments(name.to_string()))
        }
        _ => return Err(ExpressionError::UnknownFunction(name.to_string())),
    };
    Ok(value)
}

/// Bases 2 and 10 have dedicated, more accurate implementations.
fn logarithm(base: f64, x: f64) -> f64 {
    if nearly_equal(base, 2.0) {
        x.log2()
    } else if nearly_equal(base, 10.0) {
        x.log10()
    } else {
        x.log(base)
    }
}

/// Folds with `pick`. A NaN in first position makes the result NaN.
fn extreme(first: f64, rest: &[f64], pick: fn(f64, f64) -> f64) -> f64 {
    if first.is_nan() {
        first
    } else {
        rest.iter().copied().fold(first, pick)
    }
}

fn truth(condition: bool) -> f64 {
    f64::from(u8::from(condition))
}

fn nearly_equal(left: f64, right: f64) -> bool {
    (left - right).abs() <= TOLERANCE
}

/// Not the negation of [`nearly_equal`]: with a NaN involved, both are false.
fn clearly_different(left: f64, right: f64) -> bool {
    (left - right).abs() > TOLERANCE
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute(source: &str) -> Result<f64, ExpressionError> {
        let variables = BTreeMap::from([("x".to_string(), 5.0), ("sin".to_string(), 3.0)]);
        evaluate(source, &variables)
    }

    #[track_caller]
    fn assert_values(cases: &[(&str, f64)]) {
        for (source, expected) in cases {
            assert_eq!(compute(source), Ok(*expected), "{source}");
        }
    }

    #[test]
    fn each_operator_has_its_own_precedence_level() {
        assert_values(&[
            ("2 + 3 * 4", 14.0),
            ("10 - 4 - 3", 3.0),
            ("100 / 10 / 5", 2.0),
            ("2 ^ 3 ^ 2", 512.0),
            ("4 * 5 % 3", 8.0),
            ("12 / 2 * 3", 18.0),
            ("1 - 2 + 3 - 4", -2.0),
            ("1 + 1 < 3 && 2 > 1", 1.0),
        ]);
    }

    #[test]
    fn a_sign_binds_before_a_power() {
        assert_values(&[
            ("-2^2", 4.0),
            ("-x^2", 25.0),
            ("-(2^2)", -4.0),
            ("2^-1", 0.5),
            ("1 - -2", 3.0),
        ]);
    }

    #[test]
    fn comparisons_absorb_rounding_noise() {
        assert_values(&[
            ("0.1 + 0.2 == 0.3", 1.0),
            ("0.1 + 0.2 != 0.3", 0.0),
            ("!0", 1.0),
            ("!x", 0.0),
        ]);
    }

    #[test]
    fn logical_operators_return_an_operand() {
        assert_values(&[
            ("0 || 7", 7.0),
            ("4 or 7", 4.0),
            ("4 && 7", 7.0),
            ("0 and 7", 0.0),
        ]);
    }

    #[test]
    fn numbers_accept_exponents_and_magnitude_suffixes() {
        assert_values(&[
            (".5", 0.5),
            ("1e3", 1000.0),
            ("2E-2", 0.02),
            ("1.5k", 1500.0),
            ("3M", 3e6),
            ("5m", 0.005),
            ("2µ", 2e-6),
        ]);
    }

    #[test]
    fn malformed_numbers_are_rejected() {
        for source in [".", "1.2.3", "2e", "1e5e3"] {
            assert_eq!(
                compute(source),
                Err(ExpressionError::InvalidNumber(source.to_string()))
            );
        }
    }

    #[test]
    fn functions_take_optional_leading_parameters() {
        assert_values(&[
            ("log(1000)", 3.0),
            ("log(2, 8)", 3.0),
            ("round(2.5)", 3.0),
            ("round(0.25, 0.3)", 0.25),
            ("max(1; 9, 4)", 9.0),
            ("min[3, 2]", 2.0),
            ("sign(-3)", -1.0),
            ("int(-3.7)", -3.0),
        ]);
    }

    #[test]
    fn a_variable_may_share_a_function_name() {
        assert_values(&[("sin", 3.0), ("sin(0)", 0.0)]);
    }

    #[test]
    fn every_listed_function_is_callable() {
        for name in FUNCTIONS {
            let known = [&[][..], &[1.0]]
                .into_iter()
                .any(|arguments| call(name, arguments).is_ok());
            assert!(known, "{name}");
        }
    }

    #[test]
    fn errors_name_what_went_wrong() {
        for (source, message) in [
            ("y + 1", "undefined variable 'y'"),
            ("x(3)", "unknown function 'x'"),
            ("sin(1, 2)", "wrong number of arguments for function 'sin'"),
            ("2 +", "expected a value, found end of input"),
            ("(1 + 2", "expected ), found end of input"),
            ("1 2", "unexpected input at '2'"),
            ("2 * é", "expected a value, found 'é'"),
        ] {
            assert_eq!(
                compute(source).map_err(|error| error.to_string()),
                Err(message.to_string()),
                "{source}"
            );
        }
    }

    #[test]
    fn length_and_nesting_are_bounded() {
        let nested = |depth| format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
        assert_eq!(compute(&nested(MAX_DEPTH)), Ok(1.0));
        assert_eq!(
            compute(&nested(MAX_DEPTH + 1)),
            Err(ExpressionError::TooDeep)
        );
        assert_eq!(
            compute(&"-".repeat(MAX_LENGTH)),
            Err(ExpressionError::TooDeep)
        );
        assert_eq!(
            compute(&"1".repeat(MAX_LENGTH + 1)),
            Err(ExpressionError::TooLong)
        );
    }
}
