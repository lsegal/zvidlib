//! The call sites the generated matrix must cover: every call of a
//! container parser's count or allocation guard in
//! `crates/zvidlib-container/src`, outside its unit tests.
//!
//! A site is named `file:function:guard:label`: the source file's stem, the
//! function it is called from, the guard (`count`, `ensure_allocation` or
//! `ensure_bytes`), and the first string literal among its arguments - the
//! label its error names - or, when it has none, its last argument. A case
//! lists the sites it drives in [`crate::Case::covers`]; a site no case
//! lists fails the check, and so does a listed site that no longer exists.
//! Set `RESOURCE_BOUNDS_PRINT_SITES=1` to print every site's name.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const GUARDS: [&str; 3] = ["ensure_allocation", "ensure_bytes", "count"];

/// Checks the cases against the sources, returning the number of sites.
pub fn check(cases: &[crate::Case]) -> Result<usize, String> {
    self_test();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("crates/zvidlib-container/src");
    let found = scan_dir(&root).map_err(|error| format!("  cannot read {root:?}: {error}"))?;
    if std::env::var_os("RESOURCE_BOUNDS_PRINT_SITES").is_some() {
        for site in &found {
            println!("{site}");
        }
    }
    let covered: BTreeMap<&str, Vec<&str>> = cases
        .iter()
        .flat_map(|case| {
            case.covers
                .iter()
                .map(move |site| (*site, case.name.as_str()))
        })
        .fold(BTreeMap::new(), |mut map, (site, case)| {
            map.entry(site).or_insert_with(Vec::new).push(case);
            map
        });
    let mut problems = Vec::new();
    for site in &found {
        if !covered.contains_key(site.as_str()) {
            problems.push(format!(
                "  {site} has no matrix row: add a case to tests/resource_bounds/ that drives it to its limit and list it in the case's `covers`"
            ));
        }
    }
    for (site, cases) in &covered {
        if !found.contains(*site) {
            problems.push(format!(
                "  {site}, listed by {}, is not a call site any more",
                cases.join(", ")
            ));
        }
    }
    if problems.is_empty() {
        Ok(found.len())
    } else {
        Err(problems.join("\n"))
    }
}

fn scan_dir(dir: &Path) -> std::io::Result<BTreeSet<String>> {
    let mut sites = BTreeSet::new();
    let mut entries: Vec<_> = std::fs::read_dir(dir)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|entry| entry.path());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            sites.extend(scan_dir(&path)?);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
            sites.extend(scan(&stem, &std::fs::read_to_string(&path)?));
        }
    }
    Ok(sites)
}

/// The sites in one file's source, up to its `#[cfg(test)]` module.
pub fn scan(stem: &str, source: &str) -> BTreeSet<String> {
    let source = strip_tests(source);
    let bytes = source.as_bytes();
    let mut sites = BTreeSet::new();
    let mut function = String::from("<top>");
    let mut at = 0;
    while at < bytes.len() {
        // Comments and string literals cannot hold a call.
        if source[at..].starts_with("//") {
            at += source[at..].find('\n').unwrap_or(source.len() - at);
            continue;
        }
        if bytes[at] == b'"' {
            at = skip_string(bytes, at);
            continue;
        }
        if bytes[at] == b'\'' {
            at = skip_char(bytes, at);
            continue;
        }
        if !is_ident(bytes[at]) || (at > 0 && is_ident(bytes[at - 1])) {
            at += 1;
            continue;
        }
        let end = at + bytes[at..].iter().take_while(|&&b| is_ident(b)).count();
        let word = &source[at..end];
        if word == "fn" {
            let name_start = end
                + bytes[end..]
                    .iter()
                    .take_while(|b| b.is_ascii_whitespace())
                    .count();
            let name_end = name_start
                + bytes[name_start..]
                    .iter()
                    .take_while(|&&b| is_ident(b))
                    .count();
            function = source[name_start..name_end].to_owned();
            at = name_end;
            continue;
        }
        let preceded_by_dot = source[..at].trim_end().ends_with('.');
        if GUARDS.contains(&word)
            && bytes.get(end) == Some(&b'(')
            && !preceded_by_dot
            && !GUARDS.contains(&function.as_str())
        {
            let close = matching_paren(bytes, end);
            let arguments = &source[end + 1..close];
            sites.insert(format!("{stem}:{function}:{word}:{}", label(arguments)));
            at = close;
            continue;
        }
        at = end;
    }
    sites
}

fn strip_tests(source: &str) -> &str {
    let mut offset = 0;
    let mut lines = source.lines().peekable();
    while let Some(line) = lines.next() {
        if line.trim() == "#[cfg(test)]"
            && lines
                .peek()
                .is_some_and(|next| next.trim_start().starts_with("mod "))
        {
            return &source[..offset];
        }
        offset += line.len() + 1;
    }
    source
}

fn label(arguments: &str) -> String {
    let bytes = arguments.as_bytes();
    if let Some(start) = arguments.find('"') {
        let end = skip_string(bytes, start);
        return arguments[start + 1..end - 1].to_owned();
    }
    let mut depth = 0;
    let mut last = 0;
    for (index, byte) in bytes.iter().enumerate() {
        match byte {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            b',' if depth == 0 && !arguments[index + 1..].trim().is_empty() => last = index + 1,
            _ => {}
        }
    }
    arguments[last..]
        .trim()
        .trim_end_matches(',')
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn skip_string(bytes: &[u8], start: usize) -> usize {
    let mut at = start + 1;
    while at < bytes.len() {
        match bytes[at] {
            b'\\' => at += 2,
            b'"' => return at + 1,
            _ => at += 1,
        }
    }
    at
}

/// Skips a character literal, or only the quote of a lifetime.
fn skip_char(bytes: &[u8], start: usize) -> usize {
    match bytes.get(start + 1) {
        Some(b'\\') => {
            let close = bytes[start + 2..].iter().position(|&b| b == b'\'');
            close.map_or(bytes.len(), |close| start + 3 + close)
        }
        Some(_) if bytes.get(start + 2) == Some(&b'\'') => start + 3,
        _ => start + 1,
    }
}

fn matching_paren(bytes: &[u8], open: usize) -> usize {
    let mut depth = 0;
    let mut at = open;
    while at < bytes.len() {
        match bytes[at] {
            b'"' => {
                at = skip_string(bytes, at);
                continue;
            }
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return at;
                }
            }
            _ => {}
        }
        at += 1;
    }
    bytes.len()
}

fn is_ident(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// The scanner on a known source, so a parsing slip cannot pass the check
/// by finding nothing.
fn self_test() {
    let source = "fn parse(body: &[u8]) {\n    let n = count(body, 0, max, \"edit\")?;\n    ensure_allocation(\n        n,\n        8,\n        options,\n        label,\n    )?;\n    let k = items.iter().count();\n    let q = '\"';\n}\nfn count(a: u32) {}\n#[cfg(test)]\nmod tests {\n    fn t() { count(b, 0, 1, \"x\"); }\n}\n";
    let sites: Vec<String> = scan("demo", source).into_iter().collect();
    assert_eq!(
        sites,
        [
            "demo:parse:count:edit",
            "demo:parse:ensure_allocation:label"
        ]
    );
}
