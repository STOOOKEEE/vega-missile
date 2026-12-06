//! `json.dumps(value, ensure_ascii=False)` as Python writes it: `", "` and `": "` separators,
//! raw non-ASCII text and Python's float spelling (`1e+16`, `1.5e-05`).

use std::io;

use serde::Serialize;
use serde_json::ser::{Formatter, Serializer};
use serde_json::Value;

/// Python's `repr(float)` uses fixed notation for decimal exponents in `[-4, 16)`.
const FIXED_MIN_EXPONENT: i32 = -4;
const FIXED_MAX_EXPONENT: i32 = 16;
/// Python pads exponents to two digits and always writes their sign.
const EXPONENT_DIGITS: usize = 2;

struct PythonFormatter;

impl Formatter for PythonFormatter {
    fn begin_array_value<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_key<W: ?Sized + io::Write>(&mut self, writer: &mut W, first: bool) -> io::Result<()> {
        if first {
            Ok(())
        } else {
            writer.write_all(b", ")
        }
    }

    fn begin_object_value<W: ?Sized + io::Write>(&mut self, writer: &mut W) -> io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_f64<W: ?Sized + io::Write>(&mut self, writer: &mut W, value: f64) -> io::Result<()> {
        let shortest = serde_json::to_string(&value).map_err(io::Error::other)?;
        writer.write_all(python_float(&shortest).as_bytes())
    }
}

/// Respells serde_json's shortest float (same digits as Python) the way `repr` writes it.
fn python_float(shortest: &str) -> String {
    let (sign, unsigned) = match shortest.strip_prefix('-') {
        Some(rest) => ("-", rest),
        None => ("", shortest),
    };
    let (digits, exponent) = decimal_digits(unsigned);
    let (first, rest) = digits.split_at(1);
    if !(FIXED_MIN_EXPONENT..FIXED_MAX_EXPONENT).contains(&exponent) {
        let fraction = if rest.is_empty() { String::new() } else { format!(".{rest}") };
        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{first}{fraction}e{exponent_sign}{:0>EXPONENT_DIGITS$}", exponent.unsigned_abs());
    }
    if exponent < 0 {
        let zeros = "0".repeat(exponent.unsigned_abs() as usize - 1);
        return format!("{sign}0.{zeros}{digits}");
    }
    let int_len = exponent as usize + 1;
    let padded = format!("{digits:0<int_len$}");
    let (int, fraction) = padded.split_at(int_len);
    let fraction = if fraction.is_empty() { "0" } else { fraction };
    format!("{sign}{int}.{fraction}")
}

/// Significant digits (no leading or trailing zeros) and the decimal exponent of the first one:
/// `"0.000015"` → `("15", -5)`, `"1e16"` → `("1", 16)`, `"120.0"` → `("12", 2)`.
fn decimal_digits(number: &str) -> (String, i32) {
    let (mantissa, shift) = match number.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, exponent.parse::<i32>().expect("serde_json writes integer exponents")),
        None => (number, 0),
    };
    let (int, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all = format!("{int}{fraction}");
    let leading_zeros = all.len() - all.trim_start_matches('0').len();
    let digits = all.trim_matches('0');
    if digits.is_empty() {
        return ("0".to_string(), 0);
    }
    let exponent = int.len() as i32 - 1 - leading_zeros as i32 + shift;
    (digits.to_string(), exponent)
}

/// Serializes `value` like Python's `json.dumps(value, ensure_ascii=False)`.
pub fn dumps(value: &Value) -> String {
    let mut out = Vec::new();
    let mut serializer = Serializer::with_formatter(&mut out, PythonFormatter);
    value.serialize(&mut serializer).expect("serializing a JSON value into memory cannot fail");
    String::from_utf8(out).expect("serde_json writes UTF-8")
}

/// Python's `str` of a value in the template: strings verbatim, anything else as JSON.
pub fn as_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => dumps(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn writes_like_python() {
        let value = json!({"a": [1, 2.5, true, null], "é": "naïve \"q\"\n", "big": 1e16, "small": 0.000015});
        assert_eq!(dumps(&value), r#"{"a": [1, 2.5, true, null], "é": "naïve \"q\"\n", "big": 1e+16, "small": 1.5e-05}"#);
    }

    #[test]
    fn spells_floats_like_python_repr() {
        let cases = [
            (0.000015, "1.5e-05"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123.0, "123.0"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (1e15, "1000000000000000.0"),
            (-0.5, "-0.5"),
            (1234567.125, "1234567.125"),
            (1e-7, "1e-07"),
            (f64::MAX, "1.7976931348623157e+308"),
            (5e-324, "5e-324"),
            (0.0, "0.0"),
            (100.0, "100.0"),
        ];
        for (value, python) in cases {
            assert_eq!(dumps(&serde_json::json!(value)), python, "{value:e}");
        }
    }
}
