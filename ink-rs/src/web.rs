//! The web tool: search (Bing RSS, DuckDuckGo HTML as fallback) and page reading - no accounts or API keys.
use anyhow::{bail, Result};
use regex::Regex;
use std::time::Duration;

const UA: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36";

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder().timeout_global(Some(Duration::from_secs(30))).http_status_as_error(false).build().into()
}

fn get(url: &str) -> Result<(String, String)> {
    let mut r = agent().get(url).header("User-Agent", UA).header("Accept-Language", "en-US,en;q=0.9").call()?;
    let st = r.status().as_u16();
    let fin = ureq::ResponseExt::get_uri(&r).to_string();
    let body = r.body_mut().with_config().limit(5_000_000).read_to_string().unwrap_or_default();
    if st >= 400 {
        bail!("HTTP {st} from {url}");
    }
    Ok((body, fin))
}

fn text(fragment: &str) -> String {
    let t = Regex::new(r"<[^>]+>").unwrap().replace_all(fragment, " ");
    let t = t.replace("<![CDATA[", "").replace("]]>", "");
    html_escape::decode_html_entities(&t).split_whitespace().collect::<Vec<_>>().join(" ")
}

pub fn search(q: &str, limit: usize) -> Result<Vec<(String, String, String)>> {
    let url = format!("https://www.bing.com/search?format=rss&count=20&q={}", urlenc(q));
    let mut out = Vec::new();
    if let Ok((feed, _)) = get(&url) {
        let item = Regex::new(r"(?s)<item>(.*?)</item>").unwrap();
        for m in item.captures_iter(&feed) {
            let it = &m[1];
            let tag = |t: &str| Regex::new(&format!(r"(?s)<{t}>(.*?)</{t}>")).unwrap().captures(it).map(|c| c[1].to_string()).unwrap_or_default();
            out.push((text(&tag("title")), html_escape::decode_html_entities(&tag("link")).into_owned(), text(&tag("description"))));
            if out.len() >= limit {
                return Ok(out);
            }
        }
    }
    if !out.is_empty() {
        return Ok(out);
    }
    // DuckDuckGo's HTML results
    let mut r = agent().post("https://html.duckduckgo.com/html/").header("User-Agent", UA).send_form([("q", q)])?;
    let page = r.body_mut().with_config().limit(5_000_000).read_to_string().unwrap_or_default();
    let a = Regex::new(r#"(?s)class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#).unwrap();
    let sn = Regex::new(r#"(?s)class="result__snippet"[^>]*>(.*?)</a>"#).unwrap();
    for block in page.split("<div class=\"result results_links").skip(1) {
        let Some(m) = a.captures(block) else { continue };
        let mut u = html_escape::decode_html_entities(&m[1]).into_owned();
        if let Some(i) = u.find("uddg=") {
            let enc = u[i + 5..].split('&').next().unwrap_or("").to_string();
            u = urldec(&enc);
        }
        if u.contains("duckduckgo.com/y.js") {
            continue;
        }
        out.push((text(&m[2]), u, sn.captures(block).map(|c| text(&c[1])).unwrap_or_default()));
        if out.len() >= limit {
            break;
        }
    }
    if out.is_empty() && page.to_lowercase().contains("anomaly") {
        bail!("no results: Bing returned none and DuckDuckGo is rate-limiting this IP right now");
    }
    Ok(out)
}

/// (final url, title, readable text)
pub fn fetch(url: &str, max_chars: usize) -> Result<(String, String, String)> {
    let (page, fin) = get(url)?;
    let title = Regex::new(r"(?is)<title[^>]*>(.*?)</title>").unwrap().captures(&page).map(|c| text(&c[1])).unwrap_or_default();
    let mut body = Regex::new(r"(?is)<!--.*?-->").unwrap().replace_all(&page, " ").into_owned();
    for tag in ["script", "style", "noscript", "svg", "head", "template"] {
        body = Regex::new(&format!(r"(?is)<{tag}\b[^>]*>.*?</{tag}\s*>")).unwrap().replace_all(&body, " ").into_owned();
    }
    let body = Regex::new(r"(?is)<(br|p|div|li|h[1-6]|tr|section|article|header|footer)\b[^>]*>").unwrap().replace_all(&body, "\u{0}");
    let body = Regex::new(r"(?s)<[^>]*>").unwrap().replace_all(&body, " ");
    let body = html_escape::decode_html_entities(&body).into_owned();
    let t: Vec<String> = body.split('\u{0}').map(|x| x.split_whitespace().collect::<Vec<_>>().join(" ")).filter(|l| !l.is_empty()).collect();
    let t = t.join("\n");
    Ok((fin, title, t.chars().take(max_chars).collect()))
}

fn urlenc(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn urldec(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(if b[i] == b'+' { b' ' } else { b[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// -> (result, summary)
pub fn tool(query: &str, url: &str) -> Result<(String, String)> {
    if !url.trim().is_empty() {
        let (fin, title, t) = fetch(url.trim(), 20000)?;
        let n = t.len();
        return Ok((format!("{title}\n{fin}\n\n{t}"), format!("read {n} chars")));
    }
    if !query.trim().is_empty() {
        let rows = search(query.trim(), 8)?;
        let n = rows.len();
        let body = rows.iter().enumerate().map(|(i, (t, u, s))| format!("{}. {t}\n{u}\n{s}", i + 1)).collect::<Vec<_>>().join("\n\n");
        return Ok((if body.is_empty() { "No results.".into() } else { body }, format!("{n} results")));
    }
    bail!("give query (to search) or url (to read a page)")
}
