//! RediSearch query syntax to Lucene query syntax.
//!
//! `db.idx.fulltext.queryNodes` takes a RediSearch query, the syntax FalkorDB has always
//! accepted. The native index evaluates Lucene queries, as the tree tantivy's grammar
//! ([`tantivy_query_grammar`]) parses them into, so a RediSearch query is first converted. The
//! conversion parses the RediSearch query ([`parse`]) and makes it a Lucene tree ([`to_ast`]), or
//! the Lucene text of one ([`to_lucene`]).
//!
//! RediSearch (dialect 1)          | Lucene
//! --------------------------------|-------------------------------
//! `a b` (intersection)            | `(+a +b)`
//! `a|b` (union)                   | `(a OR b)`
//! `-a` (not)                      | `-a` (in its intersection)
//! `~a` (optional)                 | `a` (a `SHOULD` clause)
//! `"a b"` (exact phrase)          | `"a b"`
//! `ab*` (prefix)                  | `"ab"*`
//! `%a%`, `%%a%%`, `%%%a%%%`       | `"a"~1`, `"a"~2`, `"a"~3`
//! `@f:a`, `@f|g:a`                | `f:(a)`, `(f:(a) OR g:(a))`
//! `*` (every doc)                 | `*`
//!
//! Precedence follows RediSearch's grammar (`parser.y`): `|` binds tighter than juxtaposition,
//! so `a b|c` is `a (b|c)`, and `-`, `~` and `@f:` apply to the union after them, so `-a|b` is
//! `-(a|b)`.
//!
//! A term that is not a plain word is printed single-quoted: the evaluator expands it as a term
//! (stem, phonetic code), while a double-quoted literal is an exact phrase, matched verbatim.
//! Terms are lowercased, as RediSearch lowercases them, which also keeps a term from reading as a
//! Lucene operator (`AND`, `OR`, `NOT`).

use std::fmt::Write;

use tantivy_query_grammar::{Delimiter, Occur, UserInputAst, UserInputLeaf, UserInputLiteral};

/// A parsed RediSearch query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RsQuery {
    /// Juxtaposed: every member (but the optional ones) must match.
    Intersect(Vec<Self>),
    /// `a|b`: any member matches.
    Union(Vec<Self>),
    /// `-a`
    Not(Box<Self>),
    /// `~a`
    Optional(Box<Self>),
    /// `@f|g:a`
    Field(Vec<String>, Box<Self>),
    Term(String),
    /// `"a b"`: the words as written.
    Phrase(String),
    /// `ab*`
    Prefix(String),
    /// `%a%`: a term within this Levenshtein distance.
    Fuzzy(String, u8),
    /// `*`
    All,
}

/// Parse a RediSearch query.
///
/// # Errors
/// A syntax RediSearch rejects, or one this conversion does not support (tag sets `{..}`,
/// numeric ranges `[..]`, attributes `=>{..}`, parameters `$p`).
pub fn parse(query: &str) -> Result<RsQuery, String> {
    if query.trim() == "*" {
        return Ok(RsQuery::All);
    }
    let mut p = Parser {
        chars: query.chars().collect(),
        pos: 0,
    };
    let q = p.intersect()?;
    p.skip_ws();
    if p.pos < p.chars.len() {
        return Err(p.error("unexpected input"));
    }
    q.ok_or_else(|| "Syntax error: empty query".into())
}

/// Convert a RediSearch query to Lucene syntax.
///
/// # Errors
/// See [`parse`].
/// `None` when the query can match no document: a field inside another field matches only in
/// both (RediSearch ANDs field masks), so `@title:a|@text:b` is `title:a` alone and
/// `@title:(@text:b)` is nothing, which Lucene cannot say.
pub fn to_lucene(query: &str) -> Result<Option<String>, String> {
    let Some(q) = scope_fields(parse(query)?, None) else {
        return Ok(None);
    };
    let mut out = String::new();
    print(&q, &mut out)?;
    Ok(Some(out))
}

/// Convert a RediSearch query to the tree tantivy's grammar parses [`to_lucene`]'s text into.
///
/// It does so without writing that text and reading it back. One thing differs: the grammar drops a clause
/// that repeats another, and RediSearch counts a word as often as the query has it.
///
/// # Errors
/// See [`parse`]. `None` as in [`to_lucene`].
pub fn to_ast(query: &str) -> Result<Option<UserInputAst>, String> {
    Ok(scope_fields(parse(query)?, None).map(|q| ast_of(q, None)))
}

/// `q` as a Lucene tree, its leaves in `field`.
fn ast_of(
    q: RsQuery,
    field: Option<&str>,
) -> UserInputAst {
    let literal = |phrase: String, delimiter: Delimiter, slop: u32, prefix: bool| {
        UserInputAst::Leaf(Box::new(UserInputLeaf::Literal(UserInputLiteral {
            field_name: field.map(str::to_owned),
            phrase,
            delimiter,
            slop,
            prefix,
        })))
    };
    match q {
        RsQuery::Intersect(items) => UserInputAst::Clause(
            items
                .into_iter()
                .map(|item| match item {
                    RsQuery::Not(inner) => (Some(Occur::MustNot), ast_of(*inner, field)),
                    RsQuery::Optional(inner) => (None, ast_of(*inner, field)),
                    other => (Some(Occur::Must), ast_of(other, field)),
                })
                .collect(),
        ),
        RsQuery::Union(items) => UserInputAst::Clause(
            items
                .into_iter()
                .map(|item| (Some(Occur::Should), ast_of(item, field)))
                .collect(),
        ),
        RsQuery::Not(inner) => {
            UserInputAst::Clause(vec![(Some(Occur::MustNot), ast_of(*inner, field))])
        }
        RsQuery::Optional(inner) => ast_of(*inner, field),
        RsQuery::Field(fields, inner) => match &fields[..] {
            [only] => ast_of(*inner, Some(only)),
            _ => UserInputAst::Clause(
                fields
                    .iter()
                    .map(|f| (Some(Occur::Should), ast_of((*inner).clone(), Some(f))))
                    .collect(),
            ),
        },
        // Quoted as the text quotes them ([`print`]).
        RsQuery::Term(t) if is_plain(&t) => literal(t, Delimiter::None, 0, false),
        RsQuery::Term(t) => literal(t, Delimiter::SingleQuotes, 0, false),
        RsQuery::Phrase(p) => literal(p, Delimiter::DoubleQuotes, 0, false),
        RsQuery::Prefix(p) => literal(p, Delimiter::DoubleQuotes, 0, true),
        RsQuery::Fuzzy(t, d) => literal(t, Delimiter::DoubleQuotes, d.into(), false),
        RsQuery::All => UserInputAst::Leaf(Box::new(UserInputLeaf::All)),
    }
}

/// Push every field modifier down to the leaves, narrowed by the fields `outer` allows, as
/// RediSearch's `QueryNode_SetFieldMask` ANDs masks. With no field left inside a leaf, Lucene's
/// rule that an inner `f:` replaces the outer one cannot widen a match. `None` matches no
/// document.
fn scope_fields(
    q: RsQuery,
    outer: Option<&[String]>,
) -> Option<RsQuery> {
    match q {
        RsQuery::Field(fields, inner) => {
            let fields: Vec<String> = fields
                .into_iter()
                .filter(|f| outer.is_none_or(|o| o.contains(f)))
                .collect();
            if fields.is_empty() {
                return None;
            }
            scope_fields(*inner, Some(&fields))
        }
        RsQuery::Union(items) => {
            let mut items: Vec<RsQuery> = items
                .into_iter()
                .filter_map(|i| scope_fields(i, outer))
                .collect();
            match items.len() {
                0 => None,
                1 => items.pop(),
                _ => Some(RsQuery::Union(items)),
            }
        }
        RsQuery::Intersect(items) => {
            let mut kept = Vec::with_capacity(items.len());
            let mut negated = false;
            for item in items {
                match item {
                    RsQuery::Not(inner) => {
                        negated = true;
                        if let Some(inner) = scope_fields(*inner, outer) {
                            kept.push(RsQuery::Not(Box::new(inner)));
                        }
                    }
                    RsQuery::Optional(inner) => {
                        if let Some(inner) = scope_fields(*inner, outer) {
                            kept.push(RsQuery::Optional(Box::new(inner)));
                        }
                    }
                    // A required member that matches nothing empties the intersection.
                    other => kept.push(scope_fields(other, outer)?),
                }
            }
            // Only negations of nothing were left: every document.
            if kept.is_empty() {
                return negated.then_some(RsQuery::All);
            }
            Some(RsQuery::Intersect(kept))
        }
        RsQuery::Not(inner) => {
            Some(scope_fields(*inner, outer).map_or(RsQuery::All, |i| RsQuery::Not(Box::new(i))))
        }
        RsQuery::Optional(inner) => {
            scope_fields(*inner, outer).map(|i| RsQuery::Optional(Box::new(i)))
        }
        leaf => Some(match outer {
            Some(fields) => RsQuery::Field(fields.to_vec(), Box::new(leaf)),
            None => leaf,
        }),
    }
}

struct Parser {
    chars: Vec<char>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while self.peek().is_some_and(char::is_whitespace) {
            self.pos += 1;
        }
    }

    fn error(
        &self,
        what: &str,
    ) -> String {
        format!("Syntax error at offset {}: {what}", self.pos)
    }

    /// Juxtaposed units, up to the end or a `)`.
    fn intersect(&mut self) -> Result<Option<RsQuery>, String> {
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            match self.peek() {
                None | Some(')') => break,
                _ => items.push(self.unit()?),
            }
        }
        Ok(match items.len() {
            0 => None,
            1 => items.pop(),
            _ => Some(RsQuery::Intersect(items)),
        })
    }

    /// A union, or `-`, `~` or `@fields:` applied to one.
    fn unit(&mut self) -> Result<RsQuery, String> {
        self.skip_ws();
        match self.peek() {
            Some('-') => {
                self.pos += 1;
                Ok(RsQuery::Not(Box::new(self.unit()?)))
            }
            Some('~') => {
                self.pos += 1;
                Ok(RsQuery::Optional(Box::new(self.unit()?)))
            }
            Some('@') => {
                self.pos += 1;
                let mut fields = vec![self.field_name()?];
                while self.peek() == Some('|') {
                    self.pos += 1;
                    fields.push(self.field_name()?);
                }
                if self.peek() != Some(':') {
                    return Err(self.error("expected ':' after field name"));
                }
                self.pos += 1;
                Ok(RsQuery::Field(fields, Box::new(self.unit()?)))
            }
            _ => self.union(),
        }
    }

    fn field_name(&mut self) -> Result<String, String> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_alphanumeric() || c == '_') {
            self.pos += 1;
        }
        if start == self.pos {
            return Err(self.error("expected a field name"));
        }
        Ok(self.chars[start..self.pos].iter().collect())
    }

    /// Primaries joined by `|`.
    fn union(&mut self) -> Result<RsQuery, String> {
        let mut items = vec![self.primary()?];
        loop {
            let save = self.pos;
            self.skip_ws();
            if self.peek() == Some('|') {
                self.pos += 1;
                self.skip_ws();
                items.push(self.primary()?);
            } else {
                self.pos = save;
                break;
            }
        }
        Ok(if items.len() == 1 {
            items.pop().expect("one item")
        } else {
            RsQuery::Union(items)
        })
    }

    fn primary(&mut self) -> Result<RsQuery, String> {
        match self.peek() {
            Some('(') => {
                self.pos += 1;
                let inner = self.intersect()?;
                if self.peek() != Some(')') {
                    return Err(self.error("expected ')'"));
                }
                self.pos += 1;
                inner.ok_or_else(|| self.error("empty group"))
            }
            Some('"') => {
                self.pos += 1;
                let mut phrase = String::new();
                loop {
                    match self.peek() {
                        None => return Err(self.error("unterminated phrase")),
                        Some('"') => {
                            self.pos += 1;
                            break;
                        }
                        Some('\\') if self.chars.get(self.pos + 1).is_some() => {
                            phrase.push(self.chars[self.pos + 1]);
                            self.pos += 2;
                        }
                        Some(c) => {
                            phrase.push(c);
                            self.pos += 1;
                        }
                    }
                }
                Ok(RsQuery::Phrase(phrase.to_lowercase()))
            }
            Some('%') => {
                let mut open = 0u8;
                while self.peek() == Some('%') {
                    open += 1;
                    self.pos += 1;
                }
                if open > 3 {
                    return Err(self.error("fuzzy distance above 3"));
                }
                let term = self.word()?;
                for _ in 0..open {
                    if self.peek() != Some('%') {
                        return Err(self.error("unbalanced '%'"));
                    }
                    self.pos += 1;
                }
                Ok(RsQuery::Fuzzy(term, open))
            }
            Some('*') => Err(self.error("'*' is only a query of its own")),
            // `@f:a|@g:b`: a field modifier on a union's member binds to that member.
            Some('@') => {
                self.pos += 1;
                let mut fields = vec![self.field_name()?];
                while self.peek() == Some('|') {
                    self.pos += 1;
                    fields.push(self.field_name()?);
                }
                if self.peek() != Some(':') {
                    return Err(self.error("expected ':' after field name"));
                }
                self.pos += 1;
                Ok(RsQuery::Field(fields, Box::new(self.primary()?)))
            }
            Some('{' | '[') => Err(self.error("tag and numeric filters are not supported")),
            Some('$') => Err(self.error("query parameters are not supported")),
            Some(c) if is_word_char(c) || c == '\\' => {
                let term = self.word()?;
                if self.peek() == Some('*') {
                    self.pos += 1;
                    return Ok(RsQuery::Prefix(term));
                }
                Ok(RsQuery::Term(term))
            }
            Some(c) => Err(self.error(&format!("unexpected '{c}'"))),
            None => Err(self.error("unexpected end of query")),
        }
    }

    /// A word: word chars and backslash escapes, lowercased.
    fn word(&mut self) -> Result<String, String> {
        let mut word = String::new();
        loop {
            match self.peek() {
                Some('\\') => {
                    let Some(&c) = self.chars.get(self.pos + 1) else {
                        return Err(self.error("dangling escape"));
                    };
                    word.push(c);
                    self.pos += 2;
                }
                Some(c) if is_word_char(c) => {
                    word.push(c);
                    self.pos += 1;
                }
                _ => break,
            }
        }
        if word.is_empty() {
            return Err(self.error("expected a term"));
        }
        Ok(word.to_lowercase())
    }
}

/// Whether `c` can be part of an unescaped query word: not whitespace, a control character, or
/// one of RediSearch's separator and operator marks.
const fn is_word_char(c: char) -> bool {
    !(c.is_whitespace()
        || c.is_control()
        || matches!(
            c,
            ',' | '.'
                | '/'
                | '('
                | ')'
                | '{'
                | '}'
                | '['
                | ']'
                | ':'
                | ';'
                | '\\'
                | '~'
                | '!'
                | '@'
                | '#'
                | '$'
                | '%'
                | '^'
                | '&'
                | '*'
                | '-'
                | '='
                | '+'
                | '|'
                | '\''
                | '`'
                | '"'
                | '<'
                | '>'
                | '?'
        ))
}

/// Whether `w` prints bare in Lucene: word chars Lucene's grammar treats as plain.
fn is_plain(w: &str) -> bool {
    !w.is_empty() && !w.starts_with('-') && w.chars().all(|c| c.is_alphanumeric() || c == '_')
}

fn quote_into(
    w: &str,
    q: char,
    out: &mut String,
) {
    out.push(q);
    for c in w.chars() {
        if c == q || c == '\\' {
            out.push('\\');
        }
        out.push(c);
    }
    out.push(q);
}

fn word_into(
    w: &str,
    out: &mut String,
) {
    if is_plain(w) {
        out.push_str(w);
    } else {
        quote_into(w, '\'', out);
    }
}

fn print(
    q: &RsQuery,
    out: &mut String,
) -> Result<(), String> {
    match q {
        RsQuery::Intersect(items) => {
            out.push('(');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(' ');
                }
                match item {
                    RsQuery::Not(inner) => {
                        out.push('-');
                        print(inner, out)?;
                    }
                    RsQuery::Optional(inner) => print(inner, out)?,
                    other => {
                        out.push('+');
                        print(other, out)?;
                    }
                }
            }
            out.push(')');
        }
        RsQuery::Union(items) => {
            out.push('(');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(" OR ");
                }
                print(item, out)?;
            }
            out.push(')');
        }
        RsQuery::Not(inner) => {
            out.push_str("(-");
            print(inner, out)?;
            out.push(')');
        }
        RsQuery::Optional(inner) => print(inner, out)?,
        RsQuery::Field(fields, inner) => {
            let mut one = String::new();
            print(inner, &mut one)?;
            if fields.len() > 1 {
                out.push('(');
            }
            for (i, f) in fields.iter().enumerate() {
                if i > 0 {
                    out.push_str(" OR ");
                }
                let _ = write!(out, "{f}:({one})");
            }
            if fields.len() > 1 {
                out.push(')');
            }
        }
        RsQuery::Term(t) => word_into(t, out),
        RsQuery::Phrase(p) => quote_into(p, '"', out),
        // Quoted: tantivy's grammar reads a bare `ab*` as a wildcard term, and only `"ab"*` as
        // a prefix.
        RsQuery::Prefix(p) => {
            quote_into(p, '"', out);
            out.push('*');
        }
        // Quoted: tantivy's grammar parses a slop only after a quoted literal.
        RsQuery::Fuzzy(t, d) => {
            quote_into(t, '"', out);
            let _ = write!(out, "~{d}");
        }
        RsQuery::All => out.push('*'),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lucene(q: &str) -> String {
        to_lucene(q).unwrap().expect("matches something")
    }

    #[test]
    fn terms_and_intersections() {
        assert_eq!(lucene("hello"), "hello");
        assert_eq!(lucene("Hello World"), "(+hello +world)");
        assert_eq!(lucene("a  b   c"), "(+a +b +c)");
    }

    #[test]
    fn union_binds_tighter_than_intersection() {
        assert_eq!(lucene("a|b"), "(a OR b)");
        assert_eq!(lucene("a | b"), "(a OR b)");
        assert_eq!(lucene("x a|b"), "(+x +(a OR b))");
        assert_eq!(lucene("(a|b) c"), "(+(a OR b) +c)");
    }

    #[test]
    fn not_and_optional() {
        assert_eq!(lucene("a -b"), "(+a -b)");
        assert_eq!(lucene("-b"), "(-b)");
        assert_eq!(lucene("a ~b"), "(+a b)");
        assert_eq!(lucene("a -b|c"), "(+a -(b OR c))");
    }

    #[test]
    fn phrases_prefixes_fuzzy_all() {
        assert_eq!(lucene("\"Hello World\""), "\"hello world\"");
        assert_eq!(lucene("hel*"), "\"hel\"*");
        assert_eq!(lucene("%helo%"), "\"helo\"~1");
        assert_eq!(lucene("%%helo%%"), "\"helo\"~2");
        assert_eq!(lucene("*"), "*");
    }

    #[test]
    fn fields() {
        assert_eq!(lucene("@title:hello"), "title:(hello)");
        assert_eq!(lucene("@title:(a b)"), "(+title:(a) +title:(b))");
        assert_eq!(lucene("@title|body:a"), "(title:(a) OR body:(a))");
    }

    /// An inner field matches only where the outer one allows it, as RediSearch ANDs field
    /// masks.
    #[test]
    fn nested_fields_intersect() {
        assert_eq!(lucene("@title:a|@text:b"), "title:(a)");
        assert_eq!(
            lucene("@title|text:(a @text:b)"),
            "(+(title:(a) OR text:(a)) +text:(b))"
        );
        assert_eq!(to_lucene("@title:(@text:b)").unwrap(), None);
        assert_eq!(lucene("a -@title:(@text:b)"), "(+a)");
        assert_eq!(lucene("-@title:(@text:b)"), "*");
    }

    #[test]
    fn operators_and_odd_words_are_quoted() {
        assert_eq!(lucene("AND"), "and");
        assert_eq!(lucene("caf\\-e"), "'caf-e'");
    }

    #[test]
    fn rejects_what_it_does_not_support() {
        assert!(to_lucene("@tag:{a}").is_err());
        assert!(to_lucene("@n:[1 2]").is_err());
        assert!(to_lucene("$p").is_err());
        assert!(to_lucene("(a").is_err());
        assert!(to_lucene("\"a").is_err());
        assert!(to_lucene("").is_err());
        for q in ["a *", "* a", "a|*", "(*)", "@title:*", "-*", "a ~*"] {
            assert!(to_lucene(q).is_err(), "{q}");
        }
    }

    /// Every conversion parses in tantivy's grammar.
    #[test]
    fn lucene_parses() {
        for q in [
            "hello",
            "a b",
            "a|b c",
            "a -b ~c",
            "\"a b\"",
            "ab*",
            "%ab%",
            "@title|body:(a|b) -c",
            "*",
            "caf\\-e",
        ] {
            let l = lucene(q);
            assert!(
                tantivy_query_grammar::parse_query(&l).is_ok(),
                "{q} -> {l} does not parse"
            );
        }
    }
}
