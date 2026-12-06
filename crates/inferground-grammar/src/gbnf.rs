//! GBNF (llama.cpp / xgrammar EBNF) to llguidance Lark: what SGLang's
//! llguidance backend does with an EBNF constraint (`grammar_from("ebnf", ...)`).
//!
//! Ported from guidance-ai/llguidance `python/llguidance/gbnf_to_lark.py`
//! (MIT, Copyright (c) Microsoft Corporation), as shipped in llguidance 1.9.1.
//! The output text is the same as Python's.

/// A grammar AST node; `RuleRef` points at a rule by index.
#[derive(Debug, Clone)]
enum Node {
    Literal(String),
    Regex(String),
    RuleRef(String, Option<usize>),
    Repetition(Box<Node>, usize, Option<usize>),
    Sequence(Vec<Node>),
    Alternative(Vec<Node>),
}

#[derive(Debug, Clone)]
struct Rule {
    name: String,
    alternatives: Node,
    comment: String,
    is_terminal: bool,
    /// Lark text emitted as this rule's body instead of the converted one.
    raw: Option<String>,
    /// Never a terminal (and so neither is any rule that refers to it).
    force_nonterminal: bool,
}

/// Extensions for grammars that use llguidance features GBNF lacks.
#[derive(Debug, Clone, Default)]
pub struct LarkOptions {
    /// GBNF rules converted to grammar rules even when all-terminal: rules
    /// whose raw body holds a special-token reference, which llguidance does
    /// not allow in terminals.
    pub nonterminal: Vec<String>,
    /// GBNF rules whose Lark body is given verbatim: `(name, body, terminal)`.
    /// The GBNF body of such a rule is a placeholder and is not converted.
    pub raw: Vec<(String, String, bool)>,
}

impl Node {
    fn is_atomic(&self) -> bool {
        !matches!(self, Node::Sequence(_) | Node::Alternative(_))
    }

    fn children(&self) -> Vec<&Node> {
        match self {
            Node::Repetition(node, _, _) => vec![node],
            Node::Sequence(nodes) | Node::Alternative(nodes) => nodes.iter().collect(),
            _ => Vec::new(),
        }
    }

    fn is_terminal(&self, rules: &[Rule]) -> bool {
        match self {
            Node::RuleRef(_, target) => target.is_some_and(|t| rules[t].is_terminal),
            _ => self.children().iter().all(|c| c.is_terminal(rules)),
        }
    }

    fn simplify(self) -> Node {
        match self {
            Node::Repetition(node, min, max) => Node::Repetition(Box::new(node.simplify()), min, max),
            Node::Sequence(nodes) => {
                let mut nodes: Vec<Node> = nodes.into_iter().map(Node::simplify).collect();
                if nodes.len() == 1 {
                    nodes.pop().expect("one node")
                } else {
                    Node::Sequence(nodes)
                }
            }
            Node::Alternative(alternatives) => {
                let mut alternatives: Vec<Node> = alternatives.into_iter().map(Node::simplify).collect();
                if alternatives.len() == 1 {
                    alternatives.pop().expect("one node")
                } else {
                    Node::Alternative(alternatives)
                }
            }
            other => other,
        }
    }

    fn render(&self, rules: &[Rule]) -> String {
        match self {
            Node::Literal(value) => format!("\"{value}\""),
            Node::Regex(rx) => format!("/{rx}/"),
            Node::RuleRef(name, target) => match target {
                Some(t) => rules[*t].name.clone(),
                None => name.clone(),
            },
            Node::Repetition(node, min, max) => {
                let mut inner = node.render(rules);
                if !node.is_atomic() {
                    inner = format!("({inner})");
                }
                match (min, max) {
                    (0, None) => format!("{inner}*"),
                    (1, None) => format!("{inner}+"),
                    (0, Some(1)) => format!("{inner}?"),
                    (min, max) => format!("{inner}{{{min},{}}}", max.map_or(String::new(), |m| m.to_string())),
                }
            }
            Node::Sequence(nodes) => {
                if nodes.is_empty() {
                    "\"\"".into()
                } else {
                    nodes.iter().map(|n| n.render(rules)).collect::<Vec<_>>().join(" ")
                }
            }
            Node::Alternative(alternatives) => format!(
                "({})",
                alternatives.iter().map(|a| a.render(rules)).collect::<Vec<_>>().join(" | ")
            ),
        }
    }

    fn top_render(&self, rules: &[Rule]) -> String {
        match self {
            Node::Alternative(alternatives) => alternatives
                .iter()
                .map(|a| a.render(rules))
                .collect::<Vec<_>>()
                .join("\n     | "),
            other => other.render(rules),
        }
    }

    fn resolve_refs(&mut self, index: &std::collections::HashMap<String, usize>) -> Result<(), String> {
        match self {
            Node::RuleRef(name, target) => {
                *target = Some(*index.get(name).ok_or_else(|| format!("Rule '{name}' not found"))?);
                Ok(())
            }
            Node::Repetition(node, _, _) => node.resolve_refs(index),
            Node::Sequence(nodes) | Node::Alternative(nodes) => nodes.iter_mut().try_for_each(|n| n.resolve_refs(index)),
            _ => Ok(()),
        }
    }
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    comment: String,
    _text: &'a str,
}

fn is_word_char(c: Option<char>) -> bool {
    c.is_some_and(|c| c.is_alphanumeric() || c == '-' || c == '_')
}

impl Parser<'_> {
    fn current(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek(&self, n: usize) -> String {
        self.chars.iter().skip(self.pos).take(n).collect()
    }

    fn error(&self, message: &str) -> String {
        format!("{message} at char {}", self.pos)
    }

    fn parse(&mut self) -> Result<Vec<Rule>, String> {
        self.skip_space(true);
        let mut rules = Vec::new();
        while self.current().is_some() {
            rules.push(self.parse_rule()?);
            self.skip_space(true);
        }
        // `{rule.name: rule for rule in rules}`: a later duplicate replaces the
        // earlier one in place.
        let mut deduped: Vec<Rule> = Vec::new();
        for rule in rules {
            match deduped.iter().position(|r| r.name == rule.name) {
                Some(i) => deduped[i] = rule,
                None => deduped.push(rule),
            }
        }
        Ok(deduped)
    }

    fn parse_char(&mut self) -> Result<String, String> {
        let is_hex = |s: &str| s.chars().all(|c| c.is_ascii_hexdigit());
        match self.current() {
            None => Err(self.error("Unexpected end of input")),
            Some('\\') => {
                if self.peek(2).chars().count() < 2 {
                    return Err(self.error("Incomplete escape sequence"));
                }
                self.pos += 1;
                let c = self.current().expect("peeked");
                match c {
                    '"' | '\\' | '[' | ']' | 'n' | 'r' | 't' => {
                        self.pos += 1;
                        Ok(format!("\\{c}"))
                    }
                    'x' | 'u' | 'U' => {
                        let n = match c {
                            'x' => 2,
                            'u' => 4,
                            _ => 8,
                        };
                        let hex: String = self.peek(n + 1).chars().skip(1).collect();
                        if hex.chars().count() != n || !is_hex(&hex) {
                            return Err(self.error(&format!("Invalid \\{c} escape sequence: \\{c}{hex}")));
                        }
                        self.pos += n + 1;
                        Ok(match c {
                            'x' => format!("\\x{hex}"),
                            other => format!("\\{other}{}", hex.trim_start_matches('0')),
                        })
                    }
                    other => Err(self.error(&format!("Invalid escape sequence \\{other}"))),
                }
            }
            Some(c) => {
                self.pos += 1;
                Ok(c.to_string())
            }
        }
    }

    fn parse_char_class(&mut self) -> Result<Node, String> {
        if self.current() != Some('[') {
            return Err(self.error("Expected '['"));
        }
        let mut r = String::from("[");
        self.pos += 1;
        loop {
            let c = self.parse_char()?;
            if c == "/" || c == "[" {
                r.push('\\');
            }
            r.push_str(&c);
            if c == "]" {
                break;
            }
        }
        Ok(Node::Regex(r))
    }

    fn parse_literal(&mut self) -> Result<Node, String> {
        if self.current() != Some('"') {
            return Err(self.error("Expected '\"'"));
        }
        self.pos += 1;
        let mut r = String::new();
        loop {
            let c = self.parse_char()?;
            if c == "\"" {
                break;
            }
            r.push_str(&c);
        }
        Ok(Node::Literal(r))
    }

    fn parse_name(&mut self) -> Result<String, String> {
        let start = self.pos;
        while is_word_char(self.current()) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.error("Expected name"));
        }
        Ok(self.chars[start..self.pos].iter().collect())
    }

    fn parse_int(&mut self) -> Result<usize, String> {
        let start = self.pos;
        while self.current().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(self.error("Expected integer"));
        }
        let digits: String = self.chars[start..self.pos].iter().collect();
        digits.parse().map_err(|_| self.error("Expected integer"))
    }

    fn skip_space(&mut self, newlines: bool) {
        while let Some(c) = self.current() {
            match c {
                ' ' | '\t' => self.pos += 1,
                '\r' | '\n' if newlines => self.skip_newline(),
                '#' => {
                    self.pos += 1;
                    let mut comment = String::from("//");
                    while let Some(c) = self.current().filter(|c| *c != '\r' && *c != '\n') {
                        comment.push(c);
                        self.pos += 1;
                    }
                    self.comment.push_str(&comment);
                    self.comment.push('\n');
                }
                _ => break,
            }
        }
    }

    fn skip_newline(&mut self) {
        match self.current() {
            Some('\r') => {
                self.pos += 1;
                if self.current() == Some('\n') {
                    self.pos += 1;
                }
            }
            Some('\n') => self.pos += 1,
            _ => {}
        }
    }

    fn parse_rule(&mut self) -> Result<Rule, String> {
        let name = self.parse_name()?;
        self.skip_space(false);
        if self.peek(3) != "::=" {
            return Err(self.error("Expected ::="));
        }
        self.pos += 3;
        self.skip_space(true);
        let alternatives = self.parse_alternatives(false)?;
        self.skip_newline();
        let comment = std::mem::take(&mut self.comment);
        Ok(Rule {
            name,
            alternatives,
            comment,
            is_terminal: false,
            raw: None,
            force_nonterminal: false,
        })
    }

    fn parse_alternatives(&mut self, nested: bool) -> Result<Node, String> {
        let mut alternatives = Vec::new();
        loop {
            alternatives.push(self.parse_sequence(nested)?);
            self.skip_space(nested);
            if self.current() != Some('|') {
                break;
            }
            self.pos += 1;
            self.skip_space(true);
        }
        Ok(Node::Alternative(alternatives))
    }

    fn parse_sequence(&mut self, nested: bool) -> Result<Node, String> {
        let mut nodes = Vec::new();
        while let Some(c) = self.current() {
            if c == '|' || c == ')' || (!nested && (c == '\r' || c == '\n')) {
                break;
            }
            match c {
                '"' => nodes.push(self.parse_literal()?),
                '[' => nodes.push(self.parse_char_class()?),
                '(' => nodes.push(self.parse_group(nested)?),
                '.' => {
                    nodes.push(Node::Regex(".".into()));
                    self.pos += 1;
                }
                c if is_word_char(Some(c)) => {
                    let name = self.parse_name()?;
                    nodes.push(Node::RuleRef(name, None));
                }
                _ => break,
            }
            self.skip_space(nested);
            self.parse_repetition(&mut nodes)?;
            self.skip_space(nested);
        }
        Ok(Node::Sequence(nodes))
    }

    fn parse_group(&mut self, nested: bool) -> Result<Node, String> {
        if self.current() != Some('(') {
            return Err(self.error("Expected '('"));
        }
        self.pos += 1;
        self.skip_space(true);
        let alternatives = self.parse_alternatives(true)?;
        if self.current() != Some(')') {
            return Err(self.error("Expected ')'"));
        }
        self.pos += 1;
        self.skip_space(nested);
        Ok(alternatives)
    }

    fn parse_repetition(&mut self, nodes: &mut [Node]) -> Result<(), String> {
        let Some(last) = nodes.last_mut() else {
            return Ok(());
        };
        let wrap = |last: &mut Node, min: usize, max: Option<usize>| {
            let node = std::mem::replace(last, Node::Sequence(Vec::new()));
            *last = Node::Repetition(Box::new(node), min, max);
        };
        match self.current() {
            Some('*') => {
                wrap(last, 0, None);
                self.pos += 1;
            }
            Some('+') => {
                wrap(last, 1, None);
                self.pos += 1;
            }
            Some('?') => {
                wrap(last, 0, Some(1));
                self.pos += 1;
            }
            Some('{') => {
                self.pos += 1;
                self.skip_space(true);
                let min = self.parse_int()?;
                self.skip_space(true);
                match self.current() {
                    Some('}') => {
                        wrap(last, min, Some(min));
                        self.pos += 1;
                    }
                    Some(',') => {
                        self.pos += 1;
                        self.skip_space(true);
                        let max = if self.current().is_some_and(|c| c.is_ascii_digit()) {
                            Some(self.parse_int()?)
                        } else {
                            None
                        };
                        self.skip_space(true);
                        if self.current() != Some('}') {
                            return Err(self.error("Expected '}'"));
                        }
                        wrap(last, min, max);
                        self.pos += 1;
                    }
                    _ => return Err(self.error("Expected ',' or '}'")),
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// `convert fooBar_Baz to foo_bar_baz`: `re.sub(r"([a-z])([A-Z])", r"\1_\2", name)`.
fn snake(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        out.push(chars[i]);
        if chars[i].is_ascii_lowercase() && chars.get(i + 1).is_some_and(|c| c.is_ascii_uppercase()) {
            out.push('_');
            out.push(chars[i + 1]);
            i += 2;
            continue;
        }
        i += 1;
    }
    out
}

/// `gbnf_to_lark`.
pub fn gbnf_to_lark(text: &str) -> Result<String, String> {
    gbnf_to_lark_with(text, &LarkOptions::default())
}

/// `gbnf_to_lark` with [`LarkOptions`].
pub fn gbnf_to_lark_with(text: &str, options: &LarkOptions) -> Result<String, String> {
    let mut parser = Parser {
        chars: text.chars().collect(),
        pos: 0,
        comment: String::new(),
        _text: text,
    };
    let mut rules = parser.parse()?;
    for rule in &mut rules {
        rule.force_nonterminal = options.nonterminal.contains(&rule.name);
        if let Some((_, body, terminal)) = options.raw.iter().find(|(n, _, _)| *n == rule.name) {
            rule.raw = Some(body.clone());
            rule.is_terminal = *terminal;
            rule.force_nonterminal |= !*terminal;
        }
    }
    for rule in &mut rules {
        let alternatives = std::mem::replace(&mut rule.alternatives, Node::Sequence(Vec::new()));
        rule.alternatives = alternatives.simplify();
    }
    let index: std::collections::HashMap<String, usize> =
        rules.iter().enumerate().map(|(i, r)| (r.name.clone(), i)).collect();
    for rule in &mut rules {
        rule.alternatives.resolve_refs(&index)?;
    }
    let root = *index.get("root").ok_or("No 'root' rule found")?;
    if index.contains_key("start") {
        return Err("Rule 'start' already exists".into());
    }
    rules[root].name = "start".into();
    loop {
        let mut fixed = 0;
        for i in 0..rules.len() {
            if rules[i].name != "start"
                && !rules[i].is_terminal
                && !rules[i].force_nonterminal
                && rules[i].alternatives.is_terminal(&rules)
            {
                rules[i].is_terminal = true;
                fixed += 1;
            }
        }
        if fixed == 0 {
            break;
        }
    }
    let mut names: std::collections::HashSet<String> = rules.iter().map(|r| r.name.clone()).collect();
    for rule in &mut rules {
        let base = snake(&rule.name.replace('-', "_")).to_lowercase();
        let new_name = if rule.is_terminal { base.to_uppercase() } else { base };
        if rule.name != new_name {
            if names.contains(&new_name) {
                return Err(format!("Rule '{new_name}' already exists"));
            }
            names.remove(&rule.name);
            names.insert(new_name.clone());
            rule.name = new_name;
        }
    }
    let mut out = String::from("%llguidance {}\n\n");
    let mut prev_nl = true;
    for rule in &rules {
        let body = match &rule.raw {
            Some(raw) => raw.clone(),
            None => rule.alternatives.top_render(&rules),
        };
        let s = format!("{}{}: {}", rule.comment, rule.name, body);
        let multiline = s.contains('\n');
        if !prev_nl && multiline {
            out.push('\n');
        }
        out.push_str(&s);
        out.push('\n');
        prev_nl = multiline;
        if prev_nl {
            out.push('\n');
        }
    }
    Ok(out)
}

/// `is_lark_syntax`: `(?m)^\s*(%llguidance\b|start\s*:)`.
pub fn is_lark_syntax(text: &str) -> bool {
    text.lines().any(|line| {
        let line = line.trim_start();
        line.strip_prefix("%llguidance")
            .is_some_and(|rest| !rest.starts_with(|c: char| c.is_alphanumeric() || c == '_'))
            || line.strip_prefix("start").is_some_and(|rest| rest.trim_start().starts_with(':'))
    })
}

/// `any_to_lark`.
pub fn any_to_lark(text: &str) -> Result<String, String> {
    if is_lark_syntax(text) {
        Ok(text.to_owned())
    } else {
        gbnf_to_lark(text)
    }
}
