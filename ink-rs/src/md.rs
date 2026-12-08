//! Styled lines, wrapping, and a small streaming markdown renderer for the terminal.
use crossterm::style::Color;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct St {
    pub fg: Option<Color>,
    pub bg: Option<Color>,
    pub bold: bool,
    pub dim: bool,
    pub italic: bool,
    pub strike: bool,
}
impl St {
    pub fn fg(c: Color) -> St {
        St { fg: Some(c), ..Default::default() }
    }
    pub fn bold(mut self) -> St {
        self.bold = true;
        self
    }
    pub fn dim(mut self) -> St {
        self.dim = true;
        self
    }
    pub fn italic(mut self) -> St {
        self.italic = true;
        self
    }
    pub fn strike(mut self) -> St {
        self.strike = true;
        self
    }
}

pub const ACCENT: Color = Color::Rgb { r: 215, g: 119, b: 87 };
pub const GRAY: Color = Color::Rgb { r: 136, g: 136, b: 136 };
pub const FAINT: Color = Color::Rgb { r: 96, g: 96, b: 96 };
pub const GREEN: Color = Color::Rgb { r: 78, g: 186, b: 101 };
pub const RED: Color = Color::Rgb { r: 255, g: 107, b: 128 };
pub const YELLOW: Color = Color::Rgb { r: 255, g: 193, b: 7 };
pub const BLUE: Color = Color::Rgb { r: 87, g: 105, b: 247 };
pub const PURPLE: Color = Color::Rgb { r: 175, g: 135, b: 255 };
pub const CODE: Color = Color::Rgb { r: 177, g: 185, b: 249 };

pub type Line = Vec<(String, St)>;

pub fn plain(s: &str, st: St) -> Line {
    vec![(s.to_string(), st)]
}

pub fn width(l: &Line) -> usize {
    l.iter().map(|(s, _)| s.width()).sum()
}

/// Wrap one styled line to `w` columns; continuation lines get `indent` spaces.
pub fn wrap(l: &Line, w: usize, indent: usize) -> Vec<Line> {
    let w = w.max(10);
    if width(l) <= w {
        return vec![l.clone()];
    }
    let mut out: Vec<Line> = vec![Vec::new()];
    let mut col = 0;
    for (s, st) in l {
        let mut cur = String::new();
        for ch in s.chars() {
            let cw = ch.width().unwrap_or(0);
            if col + cw > w {
                // break at the last space of this span when there is one
                let (keep, carry) = match cur.rfind(' ') {
                    Some(i) if i > 0 && cur.len() - i < 30 => (cur[..i].to_string(), cur[i + 1..].to_string()),
                    _ => (cur.clone(), String::new()),
                };
                if !keep.is_empty() {
                    out.last_mut().unwrap().push((keep, *st));
                }
                out.push(vec![(" ".repeat(indent), St::default())]);
                col = indent + carry.width();
                cur = carry;
            }
            cur.push(ch);
            col += cw;
        }
        if !cur.is_empty() {
            out.last_mut().unwrap().push((cur, *st));
        }
    }
    out
}

/// Inline markdown: **bold**, `code`, *italic*.
pub fn inline(s: &str, base: St) -> Line {
    let mut out: Line = Vec::new();
    let mut cur = String::new();
    let (mut bold, mut code, mut ital) = (false, false, false);
    let cs: Vec<char> = s.chars().collect();
    let mut i = 0;
    let flush = |cur: &mut String, out: &mut Line, bold: bool, code: bool, ital: bool| {
        if !cur.is_empty() {
            let mut st = base;
            if bold {
                st.bold = true;
            }
            if ital {
                st.italic = true;
            }
            if code {
                st.fg = Some(CODE);
            }
            out.push((std::mem::take(cur), st));
        }
    };
    while i < cs.len() {
        let c = cs[i];
        if c == '`' {
            flush(&mut cur, &mut out, bold, code, ital);
            code = !code;
        } else if !code && c == '*' && i + 1 < cs.len() && cs[i + 1] == '*' {
            flush(&mut cur, &mut out, bold, code, ital);
            bold = !bold;
            i += 1;
        } else if !code && c == '*' && i + 1 < cs.len() && cs[i + 1] != ' ' && (i == 0 || cs[i - 1] == ' ') && cs[i + 1..].contains(&'*') {
            flush(&mut cur, &mut out, bold, code, ital);
            ital = true;
        } else if !code && ital && c == '*' {
            flush(&mut cur, &mut out, bold, code, ital);
            ital = false;
        } else {
            cur.push(c);
        }
        i += 1;
    }
    flush(&mut cur, &mut out, bold, code, ital);
    out
}

/// Line-at-a-time markdown renderer (keeps the code-fence state between lines).
#[derive(Default)]
pub struct Md {
    pub in_code: bool,
}
impl Md {
    pub fn line(&mut self, raw: &str) -> Line {
        let t = raw.trim_end();
        if t.trim_start().starts_with("```") {
            self.in_code = !self.in_code;
            let lang = t.trim_start().trim_start_matches('`').trim();
            return if self.in_code && !lang.is_empty() { plain(&format!("  {lang}"), St::fg(FAINT)) } else { vec![] };
        }
        if self.in_code {
            return plain(&format!("  {t}"), St::fg(CODE));
        }
        let lead = t.len() - t.trim_start().len();
        let s = t.trim_start();
        if let Some(h) = s.strip_prefix("### ").or_else(|| s.strip_prefix("## ")).or_else(|| s.strip_prefix("# ")) {
            return inline(h, St::default().bold());
        }
        if let Some(b) = s.strip_prefix("- ").or_else(|| s.strip_prefix("* ")) {
            let mut l = plain(&format!("{}• ", " ".repeat(lead)), St::default());
            l.extend(inline(b, St::default()));
            return l;
        }
        if s.starts_with('>') {
            return inline(s.trim_start_matches('>').trim_start(), St::fg(GRAY).italic());
        }
        if s.chars().all(|c| c == '-' || c == '*' || c == '_') && s.len() >= 3 {
            return plain("─".repeat(40).as_str(), St::fg(FAINT));
        }
        let mut l = plain(&" ".repeat(lead), St::default());
        l.extend(inline(s, St::default()));
        l
    }
}
