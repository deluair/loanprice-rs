//! Zero-dependency CSV parser/writer, JSON serializer, and typed loaders for real
//! FinObservatory / Federal Reserve Z.1 / US Treasury CMT / FDIC Call Report CSV datasets.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{LoanpriceError, Result};

/// In-memory table parsed from a comma-separated values (CSV) text source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Column header names from the first record.
    pub headers: Vec<String>,
    /// Data rows aligned with `headers`.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Look up the zero-based column index for `name`.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Extract a named cell from `row_idx` as a string slice.
    pub fn cell(&self, row_idx: usize, col_name: &str) -> Result<&str> {
        let col_idx = self
            .column_index(col_name)
            .ok_or_else(|| LoanpriceError::ParseError {
                location: format!("header `{col_name}`"),
                message: "required CSV column not found".to_string(),
            })?;
        let row = self
            .rows
            .get(row_idx)
            .ok_or_else(|| LoanpriceError::ParseError {
                location: format!("row {}", row_idx + 2),
                message: "row index out of bounds".to_string(),
            })?;
        row.get(col_idx)
            .map(String::as_str)
            .ok_or_else(|| LoanpriceError::ParseError {
                location: format!("row {}, col `{col_name}`", row_idx + 2),
                message: "missing cell in CSV row".to_string(),
            })
    }

    /// Parse a named cell from `row_idx` as a finite `f64`.
    pub fn cell_f64(&self, row_idx: usize, col_name: &str) -> Result<f64> {
        let raw = self.cell(row_idx, col_name)?.trim();
        let val = raw.parse::<f64>().map_err(|e| LoanpriceError::ParseError {
            location: format!("row {}, col `{col_name}`", row_idx + 2),
            message: format!("invalid f64 `{raw}`: {e}"),
        })?;
        if !val.is_finite() {
            return Err(LoanpriceError::ParseError {
                location: format!("row {}, col `{col_name}`", row_idx + 2),
                message: format!("non-finite f64 `{raw}`"),
            });
        }
        Ok(val)
    }

    /// Parse a named cell from `row_idx` as an `i64`.
    pub fn cell_i64(&self, row_idx: usize, col_name: &str) -> Result<i64> {
        let raw = self.cell(row_idx, col_name)?.trim();
        raw.parse::<i64>().map_err(|e| LoanpriceError::ParseError {
            location: format!("row {}, col `{col_name}`", row_idx + 2),
            message: format!("invalid i64 `{raw}`: {e}"),
        })
    }

    /// Parse a named cell from `row_idx` as an optional finite `f64` (`None` when blank).
    pub fn cell_opt_f64(&self, row_idx: usize, col_name: &str) -> Result<Option<f64>> {
        let raw = self.cell(row_idx, col_name)?.trim();
        if raw.is_empty() {
            return Ok(None);
        }
        let val = raw.parse::<f64>().map_err(|e| LoanpriceError::ParseError {
            location: format!("row {}, col `{col_name}`", row_idx + 2),
            message: format!("invalid f64 `{raw}`: {e}"),
        })?;
        if !val.is_finite() {
            return Err(LoanpriceError::ParseError {
                location: format!("row {}, col `{col_name}`", row_idx + 2),
                message: format!("non-finite f64 `{raw}`"),
            });
        }
        Ok(Some(val))
    }
}

/// Parse RFC-4180-compatible CSV text (supporting quoted fields, escaped `""`, LF/CRLF).
pub fn parse_csv(input: &str) -> Result<CsvTable> {
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(ch);
            }
        } else {
            match ch {
                '"' if field.is_empty() => {
                    in_quotes = true;
                }
                ',' => {
                    row.push(std::mem::take(&mut field));
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        let _ = chars.next();
                    }
                    row.push(std::mem::take(&mut field));
                    if !(row.len() == 1 && row[0].is_empty()) {
                        records.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                }
                '\n' => {
                    row.push(std::mem::take(&mut field));
                    if !(row.len() == 1 && row[0].is_empty()) {
                        records.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                }
                _ => field.push(ch),
            }
        }
    }

    if in_quotes {
        return Err(LoanpriceError::ParseError {
            location: format!("row {}", records.len() + 1),
            message: "unterminated quoted CSV field".to_string(),
        });
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        records.push(row);
    }

    let mut iter = records.into_iter();
    let headers = iter.next().ok_or_else(|| LoanpriceError::ParseError {
        location: "line 1".to_string(),
        message: "CSV input is empty".to_string(),
    })?;
    let rows: Vec<Vec<String>> = iter.collect();
    Ok(CsvTable { headers, rows })
}

/// Stream-parse RFC-4180-compatible CSV records from any [`BufRead`] source.
pub fn parse_csv_reader<R: BufRead>(mut reader: R) -> Result<CsvTable> {
    let mut records: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut line = String::new();

    loop {
        line.clear();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| LoanpriceError::IoError {
                context: "parse_csv_reader".to_string(),
                message: e.to_string(),
            })?;
        if bytes == 0 {
            break;
        }
        if !in_quotes && row.is_empty() && field.is_empty() && !line.contains('"') {
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if !trimmed.is_empty() {
                records.push(trimmed.split(',').map(str::to_string).collect());
            }
            continue;
        }
        let mut chars = line.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_quotes {
                if ch == '"' {
                    if chars.peek() == Some(&'"') {
                        let _ = chars.next();
                        field.push('"');
                    } else {
                        in_quotes = false;
                    }
                } else {
                    field.push(ch);
                }
            } else {
                match ch {
                    '"' if field.is_empty() => {
                        in_quotes = true;
                    }
                    ',' => {
                        row.push(std::mem::take(&mut field));
                    }
                    '\r' => {
                        if chars.peek() == Some(&'\n') {
                            let _ = chars.next();
                        }
                        row.push(std::mem::take(&mut field));
                        if !(row.len() == 1 && row[0].is_empty()) {
                            records.push(std::mem::take(&mut row));
                        } else {
                            row.clear();
                        }
                    }
                    '\n' => {
                        row.push(std::mem::take(&mut field));
                        if !(row.len() == 1 && row[0].is_empty()) {
                            records.push(std::mem::take(&mut row));
                        } else {
                            row.clear();
                        }
                    }
                    _ => field.push(ch),
                }
            }
        }
    }

    if in_quotes {
        return Err(LoanpriceError::ParseError {
            location: format!("row {}", records.len() + 1),
            message: "unterminated quoted CSV field".to_string(),
        });
    }
    if !field.is_empty() || !row.is_empty() {
        row.push(field);
        records.push(row);
    }

    let mut iter = records.into_iter();
    let headers = iter.next().ok_or_else(|| LoanpriceError::ParseError {
        location: "line 1".to_string(),
        message: "CSV input is empty".to_string(),
    })?;
    let rows: Vec<Vec<String>> = iter.collect();
    Ok(CsvTable { headers, rows })
}

/// Read and stream-parse a CSV file from disk using [`BufReader`].
pub fn read_csv_file(path: &Path) -> Result<CsvTable> {
    let file = File::open(path).map_err(|e| LoanpriceError::IoError {
        context: path.display().to_string(),
        message: e.to_string(),
    })?;
    parse_csv_reader(BufReader::new(file))
}

/// Serialize and write a [`CsvTable`] to disk using RFC-4180 quoting where needed.
pub fn write_csv_file(path: &Path, table: &CsvTable) -> Result<()> {
    let mut out = String::new();
    write_csv_record(&mut out, &table.headers);
    for row in &table.rows {
        write_csv_record(&mut out, row);
    }
    fs::write(path, out).map_err(|e| LoanpriceError::IoError {
        context: path.display().to_string(),
        message: e.to_string(),
    })
}

fn write_csv_record(buf: &mut String, fields: &[String]) {
    for (idx, field) in fields.iter().enumerate() {
        if idx > 0 {
            buf.push(',');
        }
        if field.contains([',', '"', '\n', '\r']) {
            buf.push('"');
            for ch in field.chars() {
                if ch == '"' {
                    buf.push_str("\"\"");
                } else {
                    buf.push(ch);
                }
            }
            buf.push('"');
        } else {
            buf.push_str(field);
        }
    }
    buf.push('\n');
}

/// Zero-dependency JSON value tree for deterministic CLI reports and benchmark artifacts.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Finite IEEE-754 double-precision floating-point number.
    Float(f64),
    /// UTF-8 string value.
    Str(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Ordered key-value JSON object (preserving insertion order for reproducible diffs).
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serialize to compact valid JSON, rejecting non-finite floats.
    pub fn to_json_string(&self) -> Result<String> {
        let mut out = String::new();
        self.write_json(&mut out, None, 0)?;
        Ok(out)
    }

    /// Serialize to pretty-printed valid JSON with 2-space indentation.
    pub fn to_json_pretty(&self) -> Result<String> {
        let mut out = String::new();
        self.write_json(&mut out, Some(2), 0)?;
        out.push('\n');
        Ok(out)
    }

    fn write_json(&self, buf: &mut String, indent: Option<usize>, depth: usize) -> Result<()> {
        match self {
            Self::Null => buf.push_str("null"),
            Self::Bool(b) => buf.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => {
                let _ = write!(buf, "{i}");
            }
            Self::Float(v) => {
                if !v.is_finite() {
                    return Err(LoanpriceError::NumericalInstability {
                        context: "json_serialize",
                        message: format!("cannot serialize non-finite float `{v}` to JSON"),
                    });
                }
                let normalized = if *v == 0.0 { 0.0 } else { *v };
                if normalized != 0.0 && (normalized.abs() < 1e-6 || normalized.abs() >= 1e15) {
                    let _ = write!(buf, "{normalized:e}");
                } else {
                    let _ = write!(buf, "{normalized}");
                }
            }
            Self::Str(s) => write_escaped_json_string(buf, s),
            Self::Array(items) => {
                if items.is_empty() {
                    buf.push_str("[]");
                    return Ok(());
                }
                buf.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        buf.push(',');
                    }
                    if let Some(step) = indent {
                        buf.push('\n');
                        push_spaces(buf, (depth + 1) * step);
                    }
                    item.write_json(buf, indent, depth + 1)?;
                }
                if let Some(step) = indent {
                    buf.push('\n');
                    push_spaces(buf, depth * step);
                }
                buf.push(']');
            }
            Self::Object(entries) => {
                if entries.is_empty() {
                    buf.push_str("{}");
                    return Ok(());
                }
                buf.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        buf.push(',');
                    }
                    if let Some(step) = indent {
                        buf.push('\n');
                        push_spaces(buf, (depth + 1) * step);
                    }
                    write_escaped_json_string(buf, k);
                    buf.push(':');
                    if indent.is_some() {
                        buf.push(' ');
                    }
                    v.write_json(buf, indent, depth + 1)?;
                }
                if let Some(step) = indent {
                    buf.push('\n');
                    push_spaces(buf, depth * step);
                }
                buf.push('}');
            }
        }
        Ok(())
    }
}

fn push_spaces(buf: &mut String, count: usize) {
    for _ in 0..count {
        buf.push(' ');
    }
}

fn write_escaped_json_string(buf: &mut String, s: &str) {
    buf.push('"');
    for ch in s.chars() {
        match ch {
            '"' => buf.push_str("\\\""),
            '\\' => buf.push_str("\\\\"),
            '\n' => buf.push_str("\\n"),
            '\r' => buf.push_str("\\r"),
            '\t' => buf.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(buf, "\\u{:04x}", c as u32);
            }
            c => buf.push(c),
        }
    }
    buf.push('"');
}

/// One observation from Federal Reserve Z.1 `securitization_real.csv`.
#[derive(Debug, Clone, PartialEq)]
pub struct SecuritizationSeriesRow {
    /// FRED / Z.1 series identifier (e.g., `"BOGZ1FL673065105Q"`).
    pub series_id: String,
    /// ISO-8601 observation date (`YYYY-MM-DD`).
    pub date: String,
    /// Reported balance in millions of USD.
    pub value_millions: f64,
}

/// One point from US Treasury CMT `ust_yield_curve_real.csv`.
#[derive(Debug, Clone, PartialEq)]
pub struct UstYieldPoint {
    /// ISO-8601 observation date (`YYYY-MM-DD`).
    pub date: String,
    /// Raw tenor string (e.g., `"1M"`, `"1.5M"`, `"10Y"`, `"30Y"`).
    pub tenor_label: String,
    /// Maturity in years parsed from `tenor_label`.
    pub maturity_years: f64,
    /// Par yield expressed as a decimal (e.g., `0.0486` for `4.86%`).
    pub par_yield: f64,
}

/// Selected bank credit and funding metrics from `fdic_call_reports_real.csv`.
#[derive(Debug, Clone, PartialEq)]
pub struct FdicBankRow {
    /// Bank name from FFIEC Call Report.
    pub bank_name: String,
    /// ISO-8601 report date.
    pub report_date: String,
    /// Net loans and leases (thousands of USD).
    pub total_loans_net: f64,
    /// Nonaccrual loans (thousands of USD).
    pub nonaccrual_loans: f64,
    /// Loans 90+ days past due and still accruing (thousands of USD).
    pub loans_90plus_past_due: f64,
    /// Total deposits (thousands of USD).
    pub total_deposits: f64,
    /// Tier 1 regulatory capital (thousands of USD).
    pub tier1_capital: f64,
    /// Interest income (thousands of USD).
    pub interest_income: f64,
    /// Interest expense (thousands of USD).
    pub interest_expense: f64,
}

/// Parse a US Treasury CMT tenor string (`"1M"`, `"1.5M"`, `"6M"`, `"2Y"`, `"30Y"`) into years.
pub fn parse_tenor_years(tenor: &str) -> Result<f64> {
    let trimmed = tenor.trim();
    if let Some(m_str) = trimmed.strip_suffix('M') {
        let months = m_str
            .parse::<f64>()
            .map_err(|e| LoanpriceError::ParseError {
                location: format!("tenor `{tenor}`"),
                message: e.to_string(),
            })?;
        if !months.is_finite() || months <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "tenor",
                format!("non-positive month tenor `{tenor}`"),
            ));
        }
        Ok(months / 12.0)
    } else if let Some(y_str) = trimmed.strip_suffix('Y') {
        let years = y_str
            .parse::<f64>()
            .map_err(|e| LoanpriceError::ParseError {
                location: format!("tenor `{tenor}`"),
                message: e.to_string(),
            })?;
        if !years.is_finite() || years <= 0.0 {
            return Err(LoanpriceError::invalid_input(
                "tenor",
                format!("non-positive year tenor `{tenor}`"),
            ));
        }
        Ok(years)
    } else {
        Err(LoanpriceError::ParseError {
            location: format!("tenor `{tenor}`"),
            message: "expected suffix `M` or `Y`".to_string(),
        })
    }
}

/// Load Federal Reserve Z.1 securitization observations from `securitization_real.csv`.
pub fn load_securitization_csv(path: &Path) -> Result<Vec<SecuritizationSeriesRow>> {
    let table = read_csv_file(path)?;
    let mut rows = Vec::with_capacity(table.rows.len());
    for i in 0..table.rows.len() {
        rows.push(SecuritizationSeriesRow {
            series_id: table.cell(i, "series_id")?.trim().to_string(),
            date: table.cell(i, "date")?.trim().to_string(),
            value_millions: table.cell_f64(i, "value")?,
        });
    }
    Ok(rows)
}

/// Load US Treasury CMT yield curve observations for an optional target date
/// (or the latest available date when `target_date` is `None`), sorted by ascending maturity.
pub fn load_ust_yield_curve_csv(
    path: &Path,
    target_date: Option<&str>,
) -> Result<Vec<UstYieldPoint>> {
    let table = read_csv_file(path)?;
    let chosen_date: String = match target_date {
        Some(d) => d.to_string(),
        None => {
            let mut latest = String::new();
            for i in 0..table.rows.len() {
                let d = table.cell(i, "date")?.trim();
                if d > latest.as_str() {
                    latest = d.to_string();
                }
            }
            if latest.is_empty() {
                return Err(LoanpriceError::ParseError {
                    location: path.display().to_string(),
                    message: "no date rows found in UST yield curve CSV".to_string(),
                });
            }
            latest
        }
    };

    let mut points = Vec::new();
    for i in 0..table.rows.len() {
        let d = table.cell(i, "date")?.trim();
        if d != chosen_date {
            continue;
        }
        let tenor_label = table.cell(i, "tenor")?.trim().to_string();
        let maturity_years = parse_tenor_years(&tenor_label)?;
        let yield_pct = table.cell_f64(i, "yield_pct")?;
        points.push(UstYieldPoint {
            date: chosen_date.clone(),
            tenor_label,
            maturity_years,
            par_yield: yield_pct / 100.0,
        });
    }
    if points.is_empty() {
        return Err(LoanpriceError::ParseError {
            location: path.display().to_string(),
            message: format!("no UST yield curve quotes found for date `{chosen_date}`"),
        });
    }
    points.sort_by(|a, b| a.maturity_years.total_cmp(&b.maturity_years));
    Ok(points)
}

/// Load numeric bank-level credit and funding rows from `fdic_call_reports_real.csv`,
/// skipping rows with missing numeric fields up to `max_rows` (if specified).
pub fn load_fdic_call_reports_csv(
    path: &Path,
    max_rows: Option<usize>,
) -> Result<Vec<FdicBankRow>> {
    let table = read_csv_file(path)?;
    let limit = max_rows.unwrap_or(table.rows.len());
    let mut out = Vec::new();
    for i in 0..table.rows.len() {
        if out.len() >= limit {
            break;
        }
        let Ok(total_loans_net) = table.cell_f64(i, "total_loans_net") else {
            continue;
        };
        let Ok(nonaccrual_loans) = table.cell_f64(i, "nonaccrual_loans") else {
            continue;
        };
        let Ok(loans_90plus_past_due) = table.cell_f64(i, "loans_90plus_past_due") else {
            continue;
        };
        let Ok(total_deposits) = table.cell_f64(i, "total_deposits") else {
            continue;
        };
        let Ok(tier1_capital) = table.cell_f64(i, "tier1_capital") else {
            continue;
        };
        let Ok(interest_income) = table.cell_f64(i, "interest_income") else {
            continue;
        };
        let Ok(interest_expense) = table.cell_f64(i, "interest_expense") else {
            continue;
        };
        out.push(FdicBankRow {
            bank_name: table.cell(i, "bank_name")?.trim().to_string(),
            report_date: table.cell(i, "report_date")?.trim().to_string(),
            total_loans_net,
            nonaccrual_loans,
            loans_90plus_past_due,
            total_deposits,
            tier1_capital,
            interest_income,
            interest_expense,
        });
    }
    Ok(out)
}
