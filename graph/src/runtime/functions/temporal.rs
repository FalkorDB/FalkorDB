//! Temporal constructor functions.
//!
//! Constructs Cypher temporal values from maps or ISO 8601 strings.
//! All temporal types are stored internally as `i64` Unix timestamps
//! (seconds from epoch).
//!
//! ```text
//!  Cypher                 Function          Input formats
//! ────────────────────────────────────────────────────────────────────
//!  timestamp()            timestamp_fn()    (none) -> current millis
//!  date(x)                date_fn()         Map{year,month,day,week,quarter,...}
//!                                           String "YYYY-MM-DD", "YYYYMMDD",
//!                                                  "YYYY-Www-D", "YYYYDDD", ...
//!  localtime(x)           localtime_fn()    Map{hour,minute,second}
//!                                           String "HH:MM:SS", "HHMMSS", ...
//!  localdatetime(x)       localdatetime_fn() Map (date + time fields combined)
//!                                           String "YYYY-MM-DDThh:mm:ss"
//!  duration(x)            duration_fn()     Map{years,months,weeks,days,hours,...}
//!                                           String "P[nY][nM][nD]T[nH][nM][nS]"
//! ```
//!
//! ## Internal representation
//!
//! ```text
//!  Value::Date(ts)      -- seconds at midnight UTC of that date
//!  Value::Time(ts)      -- seconds since epoch for 1970-01-01 + time
//!  Value::Datetime(ts)  -- full UTC timestamp in seconds
//!  Value::Duration(ts)  -- encoded as epoch + year/month offset + day/time
//! ```
//!
//! Duration encoding uses `construct_duration_secs` to anchor the
//! year/month components to a concrete date, then adds days and
//! sub-day offsets.  `decompose_duration` reverses this for display.
//!
//! ## Date parsing modes
//!
//! The `date()` constructor supports calendar dates (YYYY-MM-DD),
//! ordinal dates (YYYYDDD), ISO week dates (YYYY-Www-D), and
//! quarter dates (via `quarter` + `dayOfQuarter` map fields).

#![allow(clippy::unnecessary_wraps)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_truncation)]

use super::{FnType, Functions, Type};
use crate::runtime::{ordermap::OrderMap, runtime::Runtime, value::Value};
use arcstr::ArcStr;
use chrono::{Datelike, NaiveDate, NaiveDateTime, NaiveTime, Utc};

/// Largest slot count of any struct constructor (`localdatetime`).
const MAX_SLOTS: usize = 10;

/// The message C gives for an unknown map key, whichever constructor it is.
const UNKNOWN_KEY: &str = "datetime components map contains an unknown key";

/// Sub-second keys C accepts on `localtime` / `localdatetime`. They are
/// type-checked but still dropped (#2585).
const SUBSECOND_KEYS: &[&str] = &["millisecond", "microsecond", "nanosecond"];

/// One map component, `None` when the key was not written. Absent and `null`
/// are different: `{month: null}` is `Some(Value::Null)` and is rejected.
type Components<'a> = [Option<&'a Value>; MAX_SLOTS];

/// Sort a map's entries into `keys` slots in one pass. Keys match
/// case-insensitively, as in C. A key in neither `keys` nor `extra`, or a
/// repeated one, is an error, reported after any bad value like C does. When
/// several values are bad the error is the last one in C's check `order`
/// (C keeps overwriting its error), whatever order the map was written in.
fn map_components<'a>(
    map: &'a OrderMap<ArcStr, Value>,
    keys: &[&str],
    extra: &[&str],
    numeric: bool,
    order: &[usize],
) -> Result<Components<'a>, String> {
    let mut out: Components = [None; MAX_SLOTS];
    let mut unknown = false;
    let mut extra_vals: Components = [None; MAX_SLOTS];
    for (k, v) in map.iter() {
        if let Some(i) = keys.iter().position(|s| s.eq_ignore_ascii_case(k)) {
            // C counts every key of the map and subtracts the components it
            // found, so a second spelling of one (`month`, `Month`) is left
            // over and counts as an unknown key. The first one is the value.
            if out[i].is_some() {
                unknown = true;
            } else {
                out[i] = Some(v);
            }
        } else if let Some(i) = extra.iter().position(|s| s.eq_ignore_ascii_case(k)) {
            if extra_vals[i].is_some() {
                unknown = true;
            } else {
                extra_vals[i] = Some(v);
            }
        } else {
            unknown = true;
        }
    }
    // The sub-second keys are checked after every other component in C.
    let mut bad = None;
    for (v, key) in extra_vals.iter().zip(extra) {
        if let Some(v) = v
            && let Err(e) = int_component(v, key)
        {
            bad = Some(e);
        }
    }
    if let Some(e) = bad {
        return Err(e);
    }
    if unknown {
        // A bad value is reported before the unknown key, as in C: an integer
        // for a date or time component, any number for a duration's.
        for &i in order {
            match out[i] {
                None | Some(Value::Int(_)) => {}
                Some(Value::Float(_)) if numeric => {}
                Some(_) if numeric => bad = Some(format!("{} must be a numerical value", keys[i])),
                Some(v) => bad = int_component(v, keys[i]).err(),
            }
        }
        return Err(bad.unwrap_or_else(|| UNKNOWN_KEY.to_string()));
    }
    Ok(out)
}

/// Components of a rewritten positional call: `args` is the slot values
/// followed by the presence mask (see `rewrite_struct_constructor`). A slot
/// whose bit is clear was not written, whatever value sits in it.
fn struct_components(args: &[Value]) -> Components<'_> {
    let (mask, slots) = if let Some((Value::Int(mask), slots)) = args.split_last() {
        (*mask, slots)
    } else {
        debug_assert!(
            false,
            "a rewritten struct constructor ends in its presence mask"
        );
        (0, &[][..])
    };
    let mut out: Components = [None; MAX_SLOTS];
    for (i, v) in slots.iter().enumerate() {
        if mask >> i & 1 == 1 {
            out[i] = Some(v);
        }
    }
    out
}

/// A date/time component must be an integer: `null`, strings and floats are
/// errors, not defaults (C: `<key> must be an integer value`).
fn int_component(
    v: &Value,
    key: &str,
) -> Result<i64, String> {
    match v {
        Value::Int(i) => Ok(*i),
        _ => Err(format!("{key} must be an integer value")),
    }
}

/// Validate the written components against `keys`; absent ones stay `None`.
/// Every one is checked, in C's `order`, and the last bad one is the error.
fn int_components(
    vals: &[Option<&Value>],
    keys: &[&str],
    order: &[usize],
) -> Result<[Option<i64>; MAX_SLOTS], String> {
    let mut out = [None; MAX_SLOTS];
    let mut bad = None;
    for &i in order {
        if let Some(v) = vals[i] {
            match int_component(v, keys[i]) {
                Ok(n) => out[i] = Some(n),
                Err(e) => bad = Some(e),
            }
        }
    }
    bad.map_or(Ok(out), Err)
}

/// Validate an optional date component against its inclusive range, with the
/// same message as the C implementation.
fn check_range(
    name: &str,
    value: Option<i64>,
    min: i64,
    max: i64,
) -> Result<(), String> {
    match value {
        Some(v) if !(min..=max).contains(&v) => Err(format!(
            "Invalid value for {name} (valid values {min} - {max})"
        )),
        _ => Ok(()),
    }
}

/// Build a NaiveDate from optional components. Supports ymd, week, and quarter modes.
///
/// Every component is range-checked before it reaches chrono: chrono's
/// `NaiveDate + TimeDelta` and `TimeDelta::days` panic on overflow, and a
/// panic here takes the whole server down.
fn date_from_components(
    year: Option<i64>,
    month: Option<i64>,
    day: Option<i64>,
    week: Option<i64>,
    day_of_week: Option<i64>,
    quarter: Option<i64>,
    day_of_quarter: Option<i64>,
) -> Result<NaiveDate, String> {
    let year = year.unwrap_or(1970);
    let year = i32::try_from(year).map_err(|_| format!("Invalid year: {year}"))?;

    if let Some(week) = week {
        check_range("week", Some(week), 1, 53)?;
        // ISO day of week, as in the string form and C: 1 = Monday .. 7 = Sunday
        check_range("dayOfWeek", day_of_week, 1, 7)?;
        let day_offset = day_of_week.unwrap_or(1) - 1;
        let jan4 =
            NaiveDate::from_ymd_opt(year, 1, 4).ok_or_else(|| format!("Invalid year: {year}"))?;
        let weekday_of_jan4 = jan4.weekday().num_days_from_monday();
        // week is in 1..=53, so the offset is at most 370 days
        let days = (week - 1) * 7 + day_offset - i64::from(weekday_of_jan4);
        return jan4
            .checked_add_signed(chrono::Duration::days(days))
            .ok_or_else(|| format!("Invalid date: year={year}, week={week}"));
    }

    if let Some(quarter) = quarter {
        check_range("quarter", Some(quarter), 1, 4)?;
        check_range("dayOfQuarter", day_of_quarter, 1, 92)?;
        let doq = day_of_quarter.unwrap_or(1);
        let quarter_start_month = ((quarter - 1) * 3 + 1) as u32;
        let base = NaiveDate::from_ymd_opt(year, quarter_start_month, 1)
            .ok_or_else(|| format!("Invalid quarter: year={year}, quarter={quarter}"))?;
        return base
            .checked_add_signed(chrono::Duration::days(doq - 1))
            .ok_or_else(|| format!("Invalid dayOfQuarter: {doq}"));
    }

    let month = month.unwrap_or(1);
    let day = day.unwrap_or(1);
    u32::try_from(month)
        .ok()
        .zip(u32::try_from(day).ok())
        .and_then(|(m, d)| NaiveDate::from_ymd_opt(year, m, d))
        .ok_or_else(|| format!("Invalid date: year={year}, month={month}, day={day}"))
}

fn date_from_values(vals: &[Option<&Value>]) -> Result<NaiveDate, String> {
    let c = int_components(&vals[..7], &DATE_SLOTS, &DATE_ORDER)?;
    date_from_components(c[0], c[1], c[2], c[3], c[4], c[5], c[6])
}

/// Presence-masked positional args to validated ints, without the
/// intermediate `Components` array: this is the per-row path.
fn struct_ints(
    args: &[Value],
    keys: &[&str],
    order: &[usize],
) -> Result<[Option<i64>; MAX_SLOTS], String> {
    let mask = if let Some(Value::Int(mask)) = args.last() {
        *mask
    } else {
        debug_assert!(
            false,
            "a rewritten struct constructor ends in its presence mask"
        );
        0
    };
    let mut out = [None; MAX_SLOTS];
    let mut bad = None;
    for &i in order {
        if mask >> i & 1 == 1 {
            match int_component(&args[i], keys[i]) {
                Ok(n) => out[i] = Some(n),
                Err(e) => bad = Some(e),
            }
        }
    }
    bad.map_or(Ok(out), Err)
}

fn time_from_components(
    hour: Option<i64>,
    minute: Option<i64>,
    second: Option<i64>,
) -> Result<NaiveTime, String> {
    let hour = hour.unwrap_or(0);
    let minute = minute.unwrap_or(0);
    let second = second.unwrap_or(0);
    // `try_from`, not `as`: 4294967297 must not wrap to 1.
    u32::try_from(hour)
        .ok()
        .zip(u32::try_from(minute).ok())
        .zip(u32::try_from(second).ok())
        .and_then(|((h, m), s)| NaiveTime::from_hms_opt(h, m, s))
        .ok_or_else(|| format!("Invalid time: hour={hour}, minute={minute}, second={second}"))
}

fn time_from_values(vals: &[Option<&Value>]) -> Result<NaiveTime, String> {
    let c = int_components(&vals[..3], &LOCALTIME_SLOTS, &LOCALTIME_ORDER)?;
    time_from_components(c[0], c[1], c[2])
}

// Parse date from ISO string formats.
fn parse_date_string(s: &str) -> Result<NaiveDate, String> {
    // Try formats with hyphens first
    if s.contains('W') {
        return parse_week_date(s);
    }
    if s.starts_with('-') {
        // Negative year - not supported
        return Err(format!("Unsupported date string: {s}"));
    }
    let digits_only: String = s.chars().filter(char::is_ascii_digit).collect();
    let has_hyphens = s.contains('-');

    if has_hyphens {
        // YYYY-MM-DD or YYYY-MM
        let parts: Vec<&str> = s.split('-').collect();
        match parts.len() {
            1 => {
                let year: i32 = parts[0].parse().map_err(|_| format!("Invalid year: {s}"))?;
                NaiveDate::from_ymd_opt(year, 1, 1).ok_or_else(|| format!("Invalid date: {s}"))
            }
            2 => {
                let year: i32 = parts[0].parse().map_err(|_| format!("Invalid year: {s}"))?;
                let month: u32 = parts[1]
                    .parse()
                    .map_err(|_| format!("Invalid month: {s}"))?;
                NaiveDate::from_ymd_opt(year, month, 1).ok_or_else(|| format!("Invalid date: {s}"))
            }
            3 => {
                let year: i32 = parts[0].parse().map_err(|_| format!("Invalid year: {s}"))?;
                let month: u32 = parts[1]
                    .parse()
                    .map_err(|_| format!("Invalid month: {s}"))?;
                let day: u32 = parts[2].parse().map_err(|_| format!("Invalid day: {s}"))?;
                NaiveDate::from_ymd_opt(year, month, day)
                    .ok_or_else(|| format!("Invalid date: {s}"))
            }
            _ => Err(format!("Invalid date string: {s}")),
        }
    } else {
        // Compact formats: YYYY, YYYYMM, YYYYDDD, YYYYMMDD.
        // `digits_only` drops non-digits rather than rejecting them, so
        // `date('2o15o7o21')` would otherwise dispatch on `20150721` and answer
        // 2015-07-21. Every documented compact form is already all digits, so
        // nothing valid is lost by refusing the rest. A closure, not
        // `char::is_ascii_digit` directly: that takes `&char`, and `all` hands
        // the predicate a `char` by value (`filter`, above, is handed a `&char`,
        // which is why it can be written bare).
        if !s.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!("Invalid date string: {s}"));
        }
        match digits_only.len() {
            4 => {
                let year: i32 = digits_only
                    .parse()
                    .map_err(|_| format!("Invalid year: {s}"))?;
                NaiveDate::from_ymd_opt(year, 1, 1).ok_or_else(|| format!("Invalid date: {s}"))
            }
            6 => {
                let year: i32 = digits_only[..4]
                    .parse()
                    .map_err(|_| format!("Invalid year: {s}"))?;
                let month: u32 = digits_only[4..6]
                    .parse()
                    .map_err(|_| format!("Invalid month: {s}"))?;
                NaiveDate::from_ymd_opt(year, month, 1).ok_or_else(|| format!("Invalid date: {s}"))
            }
            7 => {
                // YYYYDDD - ordinal day
                let year: i32 = digits_only[..4]
                    .parse()
                    .map_err(|_| format!("Invalid year: {s}"))?;
                let ordinal: u32 = digits_only[4..7]
                    .parse()
                    .map_err(|_| format!("Invalid ordinal: {s}"))?;
                NaiveDate::from_yo_opt(year, ordinal)
                    .ok_or_else(|| format!("Invalid ordinal date: {s}"))
            }
            8 => {
                let year: i32 = digits_only[..4]
                    .parse()
                    .map_err(|_| format!("Invalid year: {s}"))?;
                let month: u32 = digits_only[4..6]
                    .parse()
                    .map_err(|_| format!("Invalid month: {s}"))?;
                let day: u32 = digits_only[6..8]
                    .parse()
                    .map_err(|_| format!("Invalid day: {s}"))?;
                NaiveDate::from_ymd_opt(year, month, day)
                    .ok_or_else(|| format!("Invalid date: {s}"))
            }
            _ => Err(format!("Invalid date string: {s}")),
        }
    }
}

fn parse_week_date(s: &str) -> Result<NaiveDate, String> {
    // Formats: YYYY-Www, YYYY-Www-D, YYYYWww, YYYYWwwD
    let s = s.replace('-', "");
    let w_pos = s
        .find('W')
        .ok_or_else(|| format!("Invalid week date: {s}"))?;
    let year: i32 = s[..w_pos]
        .parse()
        .map_err(|_| format!("Invalid year in week date: {s}"))?;
    let rest = &s[w_pos + 1..];

    let (week, dow) = if rest.len() <= 2 {
        let week: u32 = rest.parse().map_err(|_| format!("Invalid week: {s}"))?;
        (week, chrono::Weekday::Mon)
    } else {
        // `split_at_checked` rather than `rest[..2]`: byte 2 may fall inside a
        // multi-byte character, and slicing there panics.
        let (week, d) = rest
            .split_at_checked(2)
            .ok_or_else(|| format!("Invalid week: {s}"))?;
        let week: u32 = week.parse().map_err(|_| format!("Invalid week: {s}"))?;
        let d: u32 = d.parse().map_err(|_| format!("Invalid day of week: {s}"))?;
        let weekday = match d {
            1 => chrono::Weekday::Mon,
            2 => chrono::Weekday::Tue,
            3 => chrono::Weekday::Wed,
            4 => chrono::Weekday::Thu,
            5 => chrono::Weekday::Fri,
            6 => chrono::Weekday::Sat,
            7 => chrono::Weekday::Sun,
            _ => return Err(format!("Invalid day of week: {d}")),
        };
        (week, weekday)
    };

    NaiveDate::from_isoywd_opt(year, week, dow)
        .ok_or_else(|| format!("Invalid ISO week date: year={year}, week={week}"))
}

// Parse time from string formats.
fn parse_time_string(s: &str) -> Result<NaiveTime, String> {
    // Strip fractional part
    let s = s.split('.').next().unwrap_or(s);
    let has_colons = s.contains(':');

    if has_colons {
        let parts: Vec<&str> = s.split(':').collect();
        let hour: u32 = parts[0].parse().map_err(|_| format!("Invalid hour: {s}"))?;
        let minute: u32 = if parts.len() > 1 {
            parts[1]
                .parse()
                .map_err(|_| format!("Invalid minute: {s}"))?
        } else {
            0
        };
        let second: u32 = if parts.len() > 2 {
            parts[2]
                .parse()
                .map_err(|_| format!("Invalid second: {s}"))?
        } else {
            0
        };
        NaiveTime::from_hms_opt(hour, minute, second).ok_or_else(|| format!("Invalid time: {s}"))
    } else {
        let digits: String = s.chars().filter(char::is_ascii_digit).collect();
        // Same as the compact date branch: `localtime('xx123456yy')` must not
        // parse as 12:34:56. The fraction was already stripped above.
        if !s.chars().all(|c| c.is_ascii_digit()) {
            return Err(format!("Invalid time string: {s}"));
        }
        match digits.len() {
            2 => {
                let hour: u32 = digits.parse().map_err(|_| format!("Invalid hour: {s}"))?;
                NaiveTime::from_hms_opt(hour, 0, 0).ok_or_else(|| format!("Invalid time: {s}"))
            }
            4 => {
                let hour: u32 = digits[..2]
                    .parse()
                    .map_err(|_| format!("Invalid hour: {s}"))?;
                let min: u32 = digits[2..4]
                    .parse()
                    .map_err(|_| format!("Invalid minute: {s}"))?;
                NaiveTime::from_hms_opt(hour, min, 0).ok_or_else(|| format!("Invalid time: {s}"))
            }
            6 => {
                let hour: u32 = digits[..2]
                    .parse()
                    .map_err(|_| format!("Invalid hour: {s}"))?;
                let min: u32 = digits[2..4]
                    .parse()
                    .map_err(|_| format!("Invalid minute: {s}"))?;
                let sec: u32 = digits[4..6]
                    .parse()
                    .map_err(|_| format!("Invalid second: {s}"))?;
                NaiveTime::from_hms_opt(hour, min, sec).ok_or_else(|| format!("Invalid time: {s}"))
            }
            _ => Err(format!("Invalid time string: {s}")),
        }
    }
}

// Parse ISO 8601 datetime string.
fn parse_datetime_string(s: &str) -> Result<NaiveDateTime, String> {
    // Split on T to separate date and time
    let (date_part, time_part) = s
        .find('T')
        .map_or((s, None), |t_pos| (&s[..t_pos], Some(&s[t_pos + 1..])));

    let date = parse_date_string(date_part)?;

    let time = if let Some(tp) = time_part {
        parse_time_string(tp)?
    } else {
        NaiveTime::from_hms_opt(0, 0, 0).unwrap()
    };

    Ok(NaiveDateTime::new(date, time))
}

// Parse ISO 8601 duration string: P[nY][nM][nD][T[nH][nM][nS]]
fn parse_duration_string(s: &str) -> Result<(i64, i64, i64, i64, i64, i64, i64), String> {
    let s = s
        .strip_prefix('P')
        .ok_or_else(|| format!("Duration string must start with 'P': {s}"))?;

    let (date_part, time_part) = s
        .find('T')
        .map_or((s, None), |t_pos| (&s[..t_pos], Some(&s[t_pos + 1..])));

    let mut years = 0i64;
    let mut months = 0i64;
    let mut days = 0i64;
    let mut hours = 0i64;
    let mut minutes = 0i64;
    let mut seconds = 0i64;

    // Parse date part
    let mut num_buf = String::new();
    for ch in date_part.chars() {
        if ch.is_ascii_digit() || ch == '-' {
            num_buf.push(ch);
        } else {
            let n: i64 = num_buf
                .parse()
                .map_err(|_| format!("Invalid number in duration: {num_buf}"))?;
            num_buf.clear();
            match ch {
                'Y' => years = n,
                'M' => months = n,
                'W' => {
                    days = n
                        .checked_mul(7)
                        .and_then(|w| days.checked_add(w))
                        .ok_or_else(|| format!("Duration overflow: weeks={n}"))?;
                }
                'D' => {
                    days = days
                        .checked_add(n)
                        .ok_or_else(|| format!("Duration overflow: days={n}"))?;
                }
                _ => return Err(format!("Unknown duration component: {ch}")),
            }
        }
    }

    // A trailing number with no unit (`P5`, `P1Y5`, `P-`) is not a duration.
    if !num_buf.is_empty() {
        return Err(format!("Duration component has no unit: {num_buf}"));
    }

    // Parse time part
    if let Some(tp) = time_part {
        num_buf.clear();
        for ch in tp.chars() {
            if ch.is_ascii_digit() || ch == '-' || ch == '.' {
                num_buf.push(ch);
            } else {
                let n: i64 = num_buf
                    .split('.')
                    .next()
                    .unwrap_or(&num_buf)
                    .parse()
                    .map_err(|_| format!("Invalid number in duration: {num_buf}"))?;
                num_buf.clear();
                match ch {
                    'H' => hours = n,
                    'M' => minutes = n,
                    'S' => seconds = n,
                    _ => return Err(format!("Unknown duration time component: {ch}")),
                }
            }
        }
        if !num_buf.is_empty() {
            return Err(format!("Duration component has no unit: {num_buf}"));
        }
    }

    Ok((years, months, 0, days, hours, minutes, seconds))
}

/// Days from 1970-01-01 to the given (year, month, day) — Howard Hinnant's civil-from-days.
/// Avoids chrono allocation/validation on the duration hot path.
#[inline]
const fn days_from_civil(
    y: i32,
    m: u32,
    d: u32,
) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u32; // [0, 399]
    let mp = if m > 2 { m - 3 } else { m + 9 }; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era as i64 * 146_097 + doe as i64 - 719_468
}

/// Construct a duration i64 (seconds from epoch) from components.
/// The encoding stores the target datetime = epoch + years/months + days + time.
pub fn construct_duration_secs(
    years: i64,
    months: i64,
    weeks: i64,
    days: i64,
    hours: i64,
    minutes: i64,
    seconds: i64,
) -> Result<i64, String> {
    let total_month_offset = years
        .checked_mul(12)
        .and_then(|y| y.checked_add(months))
        .ok_or_else(|| format!("Duration overflow: years={years}, months={months}"))?;
    let total_month_offset_i32: i32 = total_month_offset
        .try_into()
        .map_err(|_| format!("Duration out of range: years={years}, months={months}"))?;
    let base_year = 1970i32
        .checked_add(total_month_offset_i32.div_euclid(12))
        .ok_or_else(|| format!("Duration out of range: years={years}, months={months}"))?;
    let base_month = (total_month_offset_i32.rem_euclid(12) + 1) as u32;

    let anchor_ts = days_from_civil(base_year, base_month, 1) * 86400;

    let extra = weeks
        .checked_mul(7)
        .and_then(|w| w.checked_add(days))
        .and_then(|wd| wd.checked_mul(86400))
        .and_then(|s| hours.checked_mul(3600).and_then(|h| s.checked_add(h)))
        .and_then(|s| minutes.checked_mul(60).and_then(|m| s.checked_add(m)))
        .and_then(|s| s.checked_add(seconds))
        .ok_or_else(|| {
            format!(
                "Duration overflow: weeks={weeks}, days={days}, hours={hours}, minutes={minutes}, seconds={seconds}"
            )
        })?;
    anchor_ts
        .checked_add(extra)
        .ok_or_else(|| "Duration overflow when combining components".to_string())
        .and_then(check_date_range)
}

/// Largest civil year a date or duration may reach.
///
/// `civil_from_days` returns
/// an `i32` year, so past this the year would silently wrap; the margin keeps
/// the `year - 1970` and month-carry arithmetic around it inside `i32` too.
pub const MAX_DATE_YEAR: i32 = i32::MAX - 2000;

/// The day counts of the first and last supported days, taken from the
/// Gregorian calendar itself so leap days are counted and the (asymmetric)
/// epoch-relative range is exact.
const MIN_DATE_DAYS: i64 = crate::runtime::value::days_from_civil(-MAX_DATE_YEAR, 1, 1);
const MAX_DATE_DAYS: i64 = crate::runtime::value::days_from_civil(MAX_DATE_YEAR, 12, 31);

pub fn check_date_range(ts: i64) -> Result<i64, String> {
    if !(MIN_DATE_DAYS..=MAX_DATE_DAYS).contains(&ts.div_euclid(86400)) {
        return Err("Date out of range".to_string());
    }
    Ok(ts)
}

/// Decompose a duration (seconds from epoch) into (years, months, `remaining_seconds`).
pub const fn decompose_duration(dur_secs: i64) -> Result<(i32, i32, i64), String> {
    let days = dur_secs.div_euclid(86400);
    let time_of_day = dur_secs.rem_euclid(86400);
    let (y, m, d) = crate::runtime::value::civil_from_days(days);

    let year_diff = y - 1970;
    let month_diff = m as i32 - 1;
    let remaining_secs = (d as i64 - 1) * 86400 + time_of_day;

    Ok((year_diff, month_diff, remaining_secs))
}

// ---------------------------------------------------------------------------
// Pure (Runtime-free) constructors used by the optimizer's constant-folding
// pass. The Runtime-bound versions registered below delegate to these for the
// non-zero-arg branch.
// ---------------------------------------------------------------------------

pub fn date_pure(args: &[Value]) -> Result<Value, String> {
    match args.first() {
        Some(Value::Map(map)) => {
            let d = date_from_values(&map_components(map, &DATE_SLOTS, &[], false, &DATE_ORDER)?)?;
            let ts = d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
            Ok(Value::Date(ts))
        }
        Some(Value::String(s)) => {
            let d = parse_date_string(s)?;
            let ts = d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
            Ok(Value::Date(ts))
        }
        Some(Value::Null) => Ok(Value::Null),
        _ => unreachable!(),
    }
}

pub fn localtime_pure(args: &[Value]) -> Result<Value, String> {
    match args.first() {
        Some(Value::Map(map)) => {
            let t = time_from_values(&map_components(
                map,
                &LOCALTIME_SLOTS,
                SUBSECOND_KEYS,
                false,
                &LOCALTIME_ORDER,
            )?)?;
            let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
            let dt = NaiveDateTime::new(epoch, t);
            Ok(Value::Time(dt.and_utc().timestamp()))
        }
        Some(Value::String(s)) => {
            let t = parse_time_string(s)?;
            let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
            let dt = NaiveDateTime::new(epoch, t);
            Ok(Value::Time(dt.and_utc().timestamp()))
        }
        Some(Value::Null) => Ok(Value::Null),
        _ => unreachable!(),
    }
}

pub fn localdatetime_pure(args: &[Value]) -> Result<Value, String> {
    match args.first() {
        Some(Value::Map(map)) => {
            let vals = map_components(
                map,
                &LOCALDATETIME_SLOTS,
                SUBSECOND_KEYS,
                false,
                &LOCALDATETIME_ORDER,
            )?;
            // Every component is type-checked before the date is built, as in
            // the literal-map path (`localdatetime_struct_pure`) and in C: an
            // invalid `hour` is reported even when the month is out of range.
            let c = int_components(&vals, &LOCALDATETIME_SLOTS, &LOCALDATETIME_ORDER)?;
            let d = date_from_components(c[0], c[1], c[2], c[3], c[4], c[5], c[6])?;
            let t = time_from_components(c[7], c[8], c[9])?;
            let dt = NaiveDateTime::new(d, t);
            Ok(Value::Datetime(dt.and_utc().timestamp()))
        }
        Some(Value::String(s)) => {
            let dt = parse_datetime_string(s)?;
            Ok(Value::Datetime(dt.and_utc().timestamp()))
        }
        Some(Value::Null) => Ok(Value::Null),
        _ => unreachable!(),
    }
}

pub fn duration_pure(args: &[Value]) -> Result<Value, String> {
    match args.first() {
        Some(Value::Map(map)) => duration_from_values(&map_components(
            map,
            &DURATION_SLOTS,
            &[],
            true,
            &DURATION_ORDER,
        )?),
        Some(Value::String(s)) => {
            let (years, months, weeks, days, hours, minutes, seconds) = parse_duration_string(s)?;
            let ts = construct_duration_secs(years, months, weeks, days, hours, minutes, seconds)?;
            Ok(Value::Duration(ts))
        }
        Some(Value::Null) => Ok(Value::Null),
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Positional-slot constructors. The binder rewrites Map-literal calls with
// constant string keys (e.g. `duration({months: i})`) into invocations of these
// internal functions, avoiding per-row Map+Arc allocation. Slot order is
// fixed per constructor; missing fields are passed as Value::Null.
// ---------------------------------------------------------------------------

/// Slot order: [years, months, weeks, days, hours, minutes, seconds]
const DURATION_SLOTS: [&str; 7] = [
    "years", "months", "weeks", "days", "hours", "minutes", "seconds",
];

/// Slot order: [year, month, day, week, dayOfWeek, quarter, dayOfQuarter]
const DATE_SLOTS: [&str; 7] = [
    "year",
    "month",
    "day",
    "week",
    "dayOfWeek",
    "quarter",
    "dayOfQuarter",
];

/// Slot order: [hour, minute, second]
const LOCALTIME_SLOTS: [&str; 3] = ["hour", "minute", "second"];

/// Slot order: [year, month, day, week, dayOfWeek, quarter, dayOfQuarter, hour, minute, second]
const LOCALDATETIME_SLOTS: [&str; 10] = [
    "year",
    "month",
    "day",
    "week",
    "dayOfWeek",
    "quarter",
    "dayOfQuarter",
    "hour",
    "minute",
    "second",
];

/// The order C type-checks the components in. It keeps overwriting one error
/// slot, so with several bad values the last one here is reported, whatever
/// order the map was written in. Indices are slots of the arrays above.
const DURATION_ORDER: [usize; 7] = [0, 1, 2, 3, 4, 5, 6];
/// year, quarter, dayOfQuarter, month, week, day, dayOfWeek.
const DATE_ORDER: [usize; 7] = [0, 5, 6, 1, 3, 2, 4];
const LOCALTIME_ORDER: [usize; 3] = [0, 1, 2];
/// The date components, then hour, minute, second.
const LOCALDATETIME_ORDER: [usize; 10] = [0, 5, 6, 1, 3, 2, 4, 7, 8, 9];

/// Build a duration from validated components. Each must be a number; as in C
/// a fraction carries into the smaller units (`days: 1.5` is `P1DT12H`).
#[allow(
    clippy::many_single_char_names,
    reason = "the seven duration components, in the order construct_duration_secs takes them"
)]
fn duration_from_values(vals: &[Option<&Value>]) -> Result<Value, String> {
    let mut ints = [0i64; 7];
    let mut floats = [0f64; 7];
    let mut any_float = false;
    let mut bad = None;
    for (i, (v, key)) in vals.iter().zip(&DURATION_SLOTS).enumerate() {
        match v {
            None => {}
            Some(Value::Int(n)) => {
                ints[i] = *n;
                floats[i] = *n as f64;
            }
            Some(Value::Float(f)) => {
                floats[i] = *f;
                any_float = true;
            }
            // C overwrites its error slot, so the last bad component wins.
            Some(_) => bad = Some(format!("{key} must be a numerical value")),
        }
    }
    if let Some(e) = bad {
        return Err(e);
    }
    let ts = if any_float {
        construct_duration_secs_float(floats)?
    } else {
        let [y, mo, w, d, h, mi, s] = ints;
        construct_duration_secs(y, mo, w, d, h, mi, s)?
    };
    Ok(Value::Duration(ts))
}

/// Largest total (in seconds) a float duration may reach. `i64::MAX` is about
/// 9.22e18; the headroom keeps the `f64` -> `i64` cast clear of rounding at
/// the edge, and `check_date_range` rejects far smaller values anyway.
const DURATION_SECS_LIMIT: f64 = 9.0e18;

/// Duration with fractional components, following C's `duration_from_epoch_utc`:
/// components are 32-bit floats, whole years and months anchor the date, the
/// fractions of a year / month count as 365.25 / 30.44 days, and the rest is
/// summed in seconds and truncated toward zero.
#[allow(
    clippy::suboptimal_flops,
    reason = "unfused, as C computes it: a fused multiply-add can round differently"
)]
fn construct_duration_secs_float(c: [f64; 7]) -> Result<i64, String> {
    let [years, months, weeks, days, hours, minutes, seconds] = c.map(|x| x as f32);
    if !c.iter().all(|x| x.is_finite()) {
        return Err("Duration overflow: components must be finite".to_string());
    }
    let (years, months) = (f64::from(years), f64::from(months));
    let (years_int, months_int) = (years.trunc(), months.trunc());
    let extra_days = (years - years_int) * 365.25 + (months - months_int) * 30.44;
    let total = (f64::from(weeks * 7.0 + days) + extra_days) * 86400.0
        + f64::from(hours * 3600.0)
        + f64::from(minutes * 60.0)
        + f64::from(seconds);
    if !total.is_finite() || total.abs() >= DURATION_SECS_LIMIT {
        return Err("Duration overflow".to_string());
    }
    // years_int / months_int are saturated by the cast; construct_duration_secs
    // rejects anything outside its range.
    let base = construct_duration_secs(years_int as i64, months_int as i64, 0, 0, 0, 0, 0)?;
    base.checked_add(total as i64)
        .ok_or_else(|| "Duration overflow when combining components".to_string())
        .and_then(check_date_range)
}

pub fn duration_struct_pure(args: &[Value]) -> Result<Value, String> {
    debug_assert_eq!(args.len(), 8);
    duration_from_values(&struct_components(args))
}

pub fn date_struct_pure(args: &[Value]) -> Result<Value, String> {
    debug_assert_eq!(args.len(), 8);
    let c = struct_ints(args, &DATE_SLOTS, &DATE_ORDER)?;
    let d = date_from_components(c[0], c[1], c[2], c[3], c[4], c[5], c[6])?;
    let ts = d.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
    Ok(Value::Date(ts))
}

pub fn localtime_struct_pure(args: &[Value]) -> Result<Value, String> {
    debug_assert_eq!(args.len(), 4);
    let c = struct_ints(args, &LOCALTIME_SLOTS, &LOCALTIME_ORDER)?;
    let t = time_from_components(c[0], c[1], c[2])?;
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    let dt = NaiveDateTime::new(epoch, t);
    Ok(Value::Time(dt.and_utc().timestamp()))
}

pub fn localdatetime_struct_pure(args: &[Value]) -> Result<Value, String> {
    debug_assert_eq!(args.len(), 11);
    let c = struct_ints(args, &LOCALDATETIME_SLOTS, &LOCALDATETIME_ORDER)?;
    let d = date_from_components(c[0], c[1], c[2], c[3], c[4], c[5], c[6])?;
    let t = time_from_components(c[7], c[8], c[9])?;
    let dt = NaiveDateTime::new(d, t);
    Ok(Value::Datetime(dt.and_utc().timestamp()))
}

pub fn register(funcs: &mut Functions) {
    // ── timestamp() ──
    cypher_fn!(funcs, "timestamp",
        args: [],
        ret: Type::Int,
        non_deterministic,
        fn timestamp_fn(_, args) {
            debug_assert_eq!(args, []);
            let now = Utc::now();
            Ok(Value::Int(now.timestamp_millis()))
        }
    );

    // ── date() ──
    cypher_fn!(funcs, "date",
        args: [Type::Optional(Box::new(Type::union([
            Type::Map,
            Type::String,
            Type::Null,
        ])))],
        ret: Type::union([Type::Date, Type::Null]),
        non_deterministic,
        fn date_fn(_, args) {
            if args.is_empty() {
                // Zero args: return current date
                let now = Utc::now().date_naive();
                let ts = now.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
                Ok(Value::Date(ts))
            } else {
                date_pure(args)
            }
        }
    );

    // ── localtime() ──
    cypher_fn!(funcs, "localtime",
        args: [Type::Optional(Box::new(Type::union([
            Type::Map,
            Type::String,
            Type::Null,
        ])))],
        ret: Type::union([Type::Time, Type::Null]),
        non_deterministic,
        fn localtime_fn(_, args) {
            if args.is_empty() {
                // Zero args: return current local time
                let now = Utc::now().time();
                let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
                let dt = NaiveDateTime::new(epoch, now);
                let ts = dt.and_utc().timestamp();
                Ok(Value::Time(ts))
            } else {
                localtime_pure(args)
            }
        }
    );

    // ── localdatetime() ──
    cypher_fn!(funcs, "localdatetime",
        args: [Type::Optional(Box::new(Type::union([
            Type::Map,
            Type::String,
            Type::Null,
        ])))],
        ret: Type::union([Type::Datetime, Type::Null]),
        non_deterministic,
        fn localdatetime_fn(_, args) {
            if args.is_empty() {
                // Zero args: return current local datetime
                let now = Utc::now().naive_utc();
                let ts = now.and_utc().timestamp();
                Ok(Value::Datetime(ts))
            } else {
                localdatetime_pure(args)
            }
        }
    );

    // ── duration() ──
    cypher_fn!(funcs, "duration",
        args: [Type::union([Type::Map, Type::String, Type::Null])],
        ret: Type::union([Type::Duration, Type::Null]),
        fn duration_fn(_, args) {
            duration_pure(args)
        }
    );

    // ── date.transaction() ──
    cypher_fn!(funcs, "date.transaction",
        args: [],
        ret: Type::Date,
        non_deterministic,
        fn date_transaction_fn(rt, _args) {
            let now = rt.transaction_timestamp.date_naive();
            let ts = now.and_hms_opt(0, 0, 0).unwrap().and_utc().timestamp();
            Ok(Value::Date(ts))
        }
    );

    // ── localtime.transaction() ──
    cypher_fn!(funcs, "localtime.transaction",
        args: [],
        ret: Type::Time,
        non_deterministic,
        fn localtime_transaction_fn(rt, _args) {
            let now = rt.transaction_timestamp.time();
            let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
            let dt = NaiveDateTime::new(epoch, now);
            let ts = dt.and_utc().timestamp();
            Ok(Value::Time(ts))
        }
    );

    // ── localdatetime.transaction() ──
    cypher_fn!(funcs, "localdatetime.transaction",
        args: [],
        ret: Type::Datetime,
        non_deterministic,
        fn localdatetime_transaction_fn(rt, _args) {
            let now = rt.transaction_timestamp.naive_utc();
            let ts = now.and_utc().timestamp();
            Ok(Value::Datetime(ts))
        }
    );

    // Mark temporal constructors as safe to constant-fold when called with
    // concrete arguments, and attach the positional-slot form invoked by
    // eval.rs after the binder rewrites `duration({months: i})` into
    // positional children.
    let constructor_args = || vec![Type::union([Type::Map, Type::String, Type::Null])];
    funcs.set_pure_fn("date", date_pure, constructor_args());
    funcs.set_pure_fn("localtime", localtime_pure, constructor_args());
    funcs.set_pure_fn("localdatetime", localdatetime_pure, constructor_args());
    funcs.set_pure_fn("duration", duration_pure, constructor_args());
    funcs.set_struct_fn("date", date_struct_pure, &DATE_SLOTS, true);
    funcs.set_struct_fn("localtime", localtime_struct_pure, &LOCALTIME_SLOTS, true);
    funcs.set_struct_fn(
        "localdatetime",
        localdatetime_struct_pure,
        &LOCALDATETIME_SLOTS,
        true,
    );
    funcs.set_struct_fn("duration", duration_struct_pure, &DURATION_SLOTS, true);
}

#[cfg(test)]
mod tests {
    use super::{date_pure, date_struct_pure, localdatetime_pure};
    use crate::runtime::{ordermap::OrderMap, value::Value};
    use arcstr::ArcStr;
    use std::sync::Arc;

    fn map(entries: &[(&str, i64)]) -> Value {
        Value::Map(Arc::new(OrderMap::from_vec(
            entries
                .iter()
                .map(|(k, v)| (ArcStr::from(*k), Value::Int(*v)))
                .collect(),
        )))
    }

    fn date_slots(
        year: i64,
        week: Option<i64>,
        quarter: Option<i64>,
        day_of_quarter: Option<i64>,
    ) -> Vec<Value> {
        let slot = |v: Option<i64>| v.map_or(Value::Null, Value::Int);
        // bit i set = slot i written (year is slot 0, week 3, quarter 5, dayOfQuarter 6)
        let mask = 1
            | i64::from(week.is_some()) << 3
            | i64::from(quarter.is_some()) << 5
            | i64::from(day_of_quarter.is_some()) << 6;
        vec![
            Value::Int(year),
            Value::Null,
            Value::Null,
            slot(week),
            Value::Null,
            slot(quarter),
            slot(day_of_quarter),
            Value::Int(mask),
        ]
    }

    // Out-of-range week / quarter / dayOfQuarter components used to panic in
    // chrono's `NaiveDate + TimeDelta` / `TimeDelta::days` and crash the server.
    #[test]
    fn date_out_of_range_components_error_instead_of_panicking() {
        for week in [
            0,
            54,
            10_000_000_000,
            i64::MAX,
            i64::MIN,
            -9_223_372_036_854_775_807,
        ] {
            assert!(date_pure(&[map(&[("year", 2020), ("week", week)])]).is_err());
            assert!(date_struct_pure(&date_slots(2020, Some(week), None, None)).is_err());
            assert!(localdatetime_pure(&[map(&[("year", 2020), ("week", week)])]).is_err());
        }
        for doq in [0, 93, 200, i64::MAX, i64::MIN] {
            assert!(
                date_pure(&[map(&[
                    ("year", 2020),
                    ("quarter", 2),
                    ("dayOfQuarter", doq)
                ])])
                .is_err()
            );
            assert!(date_struct_pure(&date_slots(2020, None, Some(2), Some(doq))).is_err());
        }
        for quarter in [0, 5, i64::MAX, i64::MIN, 4_294_967_297] {
            assert!(date_pure(&[map(&[("year", 2020), ("quarter", quarter)])]).is_err());
        }
        // Years outside chrono's range, at both ends, with week arithmetic that
        // would step past the representable range.
        for year in [262_143, -262_144, 262_144, i64::MAX, 4_294_969_316] {
            for week in [1, 53] {
                let _ = date_pure(&[map(&[("year", year), ("week", week)])]);
            }
        }
        assert!(date_pure(&[map(&[("year", 4_294_969_316)])]).is_err());
    }

    #[test]
    fn date_week_string_with_multibyte_char_errors_instead_of_panicking() {
        for s in ["2020W1é", "2020-W1é", "2020Wé1", "2020W€", "2020W12é"] {
            assert!(date_pure(&[Value::String(ArcStr::from(s))]).is_err());
        }
    }

    // dayOfWeek is ISO 1..=7 (7 = Sunday), like the string form and C.
    #[test]
    fn date_day_of_week_is_iso() {
        let sunday = date_pure(&[map(&[("year", 2021), ("week", 1), ("dayOfWeek", 7)])]).unwrap();
        assert_eq!(
            sunday,
            date_pure(&[Value::String(ArcStr::from("2021-W01-7"))]).unwrap()
        );
        let monday = date_pure(&[map(&[("year", 2021), ("week", 1), ("dayOfWeek", 1)])]).unwrap();
        assert_eq!(
            monday,
            date_pure(&[Value::String(ArcStr::from("2021-W01-1"))]).unwrap()
        );
        for dow in [0, 8, -1] {
            assert!(date_pure(&[map(&[("year", 2021), ("week", 1), ("dayOfWeek", dow)])]).is_err());
        }
    }

    #[test]
    fn date_in_range_components_still_work() {
        let d = |y: i32, m: u32, day: u32| {
            Value::Date(
                chrono::NaiveDate::from_ymd_opt(y, m, day)
                    .unwrap()
                    .and_hms_opt(0, 0, 0)
                    .unwrap()
                    .and_utc()
                    .timestamp(),
            )
        };
        assert_eq!(
            date_pure(&[map(&[("year", 1984), ("week", 10)])]).unwrap(),
            d(1984, 3, 5)
        );
        assert_eq!(
            date_pure(&[map(&[("year", 1918), ("week", 53)])]).unwrap(),
            d(1918, 12, 30)
        );
        assert_eq!(
            date_pure(&[map(&[("year", 1984), ("quarter", 3), ("dayOfQuarter", 45)])]).unwrap(),
            d(1984, 8, 14)
        );
        assert_eq!(
            date_pure(&[map(&[("year", 1984), ("quarter", 4), ("dayOfQuarter", 92)])]).unwrap(),
            d(1984, 12, 31)
        );
        assert_eq!(
            date_pure(&[Value::String(ArcStr::from("2015-W30-2"))]).unwrap(),
            d(2015, 7, 21)
        );
    }
}

#[cfg(test)]
mod compact_parser_rejects_junk_tests {
    use super::{parse_date_string, parse_time_string};
    use chrono::{Datelike, Timelike};

    // The compact parsers built their digit buffer with
    // `filter(char::is_ascii_digit)`, which silently dropped every other
    // character, so junk around a valid date or time parsed as the valid one.
    #[test]
    fn compact_date_rejects_embedded_letters() {
        assert!(parse_date_string("2o15o7o21").is_err());
        assert!(parse_date_string("hello20230506world").is_err());
    }

    #[test]
    fn compact_date_rejects_other_punctuation() {
        assert!(parse_date_string("+2015").is_err());
        assert!(parse_date_string("2015 07 21").is_err());
    }

    #[test]
    fn compact_date_keeps_every_documented_form() {
        let y = parse_date_string("2015").unwrap();
        assert_eq!((y.year(), y.month(), y.day()), (2015, 1, 1));
        let ym = parse_date_string("201507").unwrap();
        assert_eq!((ym.year(), ym.month(), ym.day()), (2015, 7, 1));
        let ymd = parse_date_string("20150721").unwrap();
        assert_eq!((ymd.year(), ymd.month(), ymd.day()), (2015, 7, 21));
        let ord = parse_date_string("2015202").unwrap();
        assert_eq!((ord.year(), ord.month(), ord.day()), (2015, 7, 21));
    }

    #[test]
    fn the_hyphenated_and_week_forms_are_untouched() {
        let ym = parse_date_string("2015-07").unwrap();
        assert_eq!((ym.year(), ym.month(), ym.day()), (2015, 7, 1));
        let ymd = parse_date_string("2015-07-21").unwrap();
        assert_eq!((ymd.year(), ymd.month(), ymd.day()), (2015, 7, 21));
        assert!(parse_date_string("2015-W30-2").is_ok());
    }

    #[test]
    fn colon_less_time_rejects_embedded_letters() {
        assert!(parse_time_string("xx123456yy").is_err());
    }

    #[test]
    fn colon_less_time_keeps_every_documented_form() {
        assert_eq!(parse_time_string("21").unwrap().hour(), 21);
        assert_eq!(parse_time_string("2140").unwrap().minute(), 40);
        assert_eq!(parse_time_string("214032").unwrap().second(), 32);
        // The fraction is stripped before the digits are inspected.
        assert_eq!(parse_time_string("214032.142").unwrap().second(), 32);
    }

    #[test]
    fn the_colon_time_form_is_untouched() {
        let t = parse_time_string("21:40:32").unwrap();
        assert_eq!((t.hour(), t.minute(), t.second()), (21, 40, 32));
    }
}
