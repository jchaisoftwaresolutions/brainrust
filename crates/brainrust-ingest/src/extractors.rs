use anyhow::Result;
use quick_xml::events::Event;
use quick_xml::Reader;
use std::io::{Cursor, Read};
use std::path::Path;

/// A deterministically extracted text segment with its source location span.
#[derive(Debug, Clone)]
pub struct ExtractedSegment {
    pub text: String,
    pub span_label: String,
}

const SUPPORTED_TEXT_EXTS: &[&str] = &[
    "txt", "md", "markdown", "rst", "log", "json", "jsonl", "yaml", "yml", "toml", "ini", "cfg",
    "conf", "xml", "html", "htm", "css", "scss", "rs", "py", "js", "ts", "tsx", "jsx", "go", "java",
    "c", "h", "cpp", "hpp", "cs", "rb", "php", "sh", "bash", "zsh", "ps1", "sql", "tf", "hcl",
    "dockerfile", "makefile",
];

pub fn is_supported_extension(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        // Check well-known extensionless filenames
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            let lower = name.to_ascii_lowercase();
            return matches!(
                lower.as_str(),
                "readme" | "license" | "dockerfile" | "makefile" | "claude.md"
            );
        }
        return false;
    };
    let lower = ext.to_ascii_lowercase();
    matches!(lower.as_str(), "pdf" | "docx" | "csv")
        || SUPPORTED_TEXT_EXTS.contains(&lower.as_str())
}

pub fn extract_segments(path: &Path, bytes: &[u8]) -> Result<Vec<ExtractedSegment>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    match ext.as_str() {
        "pdf" => extract_pdf(bytes),
        "docx" => extract_docx(bytes),
        "csv" => extract_csv(bytes),
        _ => extract_plain_lines(bytes),
    }
}

fn extract_plain_lines(bytes: &[u8]) -> Result<Vec<ExtractedSegment>> {
    let probe = &bytes[..bytes.len().min(4096)];
    if probe.contains(&0) {
        return Ok(Vec::new()); // binary file
    }
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Ok(Vec::new());
    }

    let mut segments = Vec::new();
    let window = 80usize;
    let mut idx = 0usize;
    while idx < lines.len() {
        let end = (idx + window).min(lines.len());
        let chunk = lines[idx..end].join("\n");
        if !chunk.trim().is_empty() {
            segments.push(ExtractedSegment {
                text: chunk,
                span_label: format!("L{}-L{}", idx + 1, end),
            });
        }
        idx = end;
    }
    Ok(segments)
}

fn extract_csv(bytes: &[u8]) -> Result<Vec<ExtractedSegment>> {
    let mut rdr = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(true)
        .from_reader(Cursor::new(bytes));

    let headers: Vec<String> = rdr
        .headers()
        .map(|h| h.iter().map(|s| s.to_string()).collect())
        .unwrap_or_default();

    let mut rows_text = Vec::new();
    for result in rdr.records() {
        let record = match result {
            Ok(r) => r,
            Err(_) => continue,
        };
        if headers.is_empty() {
            rows_text.push(record.iter().collect::<Vec<_>>().join(" | "));
        } else {
            let pairs: Vec<String> = headers
                .iter()
                .zip(record.iter())
                .map(|(h, v)| format!("{h}: {v}"))
                .collect();
            rows_text.push(pairs.join(", "));
        }
    }

    if rows_text.is_empty() {
        return Ok(Vec::new());
    }

    let mut segments = Vec::new();
    let batch = 20usize;
    let mut idx = 0usize;
    while idx < rows_text.len() {
        let end = (idx + batch).min(rows_text.len());
        segments.push(ExtractedSegment {
            text: rows_text[idx..end].join("\n"),
            span_label: format!("rows {}-{}", idx + 1, end),
        });
        idx = end;
    }
    Ok(segments)
}

fn extract_pdf(bytes: &[u8]) -> Result<Vec<ExtractedSegment>> {
    let raw = pdf_extract::extract_text_from_mem(bytes)?;
    let pages: Vec<&str> = raw.split('\x0c').collect();
    let mut segments = Vec::new();
    for (idx, page) in pages.iter().enumerate() {
        let trimmed = page.trim();
        if !trimmed.is_empty() {
            segments.push(ExtractedSegment {
                text: trimmed.to_string(),
                span_label: format!("page {}", idx + 1),
            });
        }
    }
    Ok(segments)
}

fn extract_docx(bytes: &[u8]) -> Result<Vec<ExtractedSegment>> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes))?;
    let mut doc_xml = String::new();
    {
        let mut entry = archive.by_name("word/document.xml")?;
        entry.read_to_string(&mut doc_xml)?;
    }

    let mut reader = Reader::from_str(&doc_xml);
    reader.config_mut().trim_text(false);
    let mut paragraphs = Vec::new();
    let mut current = String::new();
    let mut in_text_node = false;
    let mut buf = Vec::new();

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                if e.name().as_ref().ends_with(b":t") || e.name().as_ref() == b"t" {
                    in_text_node = true;
                }
            }
            Ok(Event::End(e)) => {
                let name = e.name();
                if name.as_ref().ends_with(b":t") || name.as_ref() == b"t" {
                    in_text_node = false;
                } else if name.as_ref().ends_with(b":p") || name.as_ref() == b"p" {
                    let trimmed = current.trim();
                    if !trimmed.is_empty() {
                        paragraphs.push(trimmed.to_string());
                    }
                    current.clear();
                }
            }
            Ok(Event::Text(e)) if in_text_node => {
                if let Ok(t) = e.unescape() {
                    current.push_str(&t);
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    if !current.trim().is_empty() {
        paragraphs.push(current.trim().to_string());
    }

    let mut segments = Vec::new();
    let batch = 20usize;
    let mut idx = 0usize;
    while idx < paragraphs.len() {
        let end = (idx + batch).min(paragraphs.len());
        segments.push(ExtractedSegment {
            text: paragraphs[idx..end].join("\n"),
            span_label: format!("para {}-{}", idx + 1, end),
        });
        idx = end;
    }
    Ok(segments)
}
