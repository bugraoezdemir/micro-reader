//! `group [--no-plates] PATH...`: micro-reader's `group_files` through the Rust API, as
//! JSON (the groups, the singles, the owner rules' warnings), for the parity checks
//! against the Python reader.

fn text(p: &std::path::Path) -> String {
    p.to_string_lossy().into_owned()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let plates = !args.iter().any(|a| a == "--no-plates");
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    match micro_reader::group_files(&paths, plates) {
        Ok(g) => {
            let groups: Vec<serde_json::Value> = g.groups.iter().map(|x| serde_json::json!({
                "kind": x.kind.name(),
                "main": x.main.as_deref().map(text),
                "expected": text(&x.expected),
                "format": x.format,
                "parts": x.parts.iter().map(|p| text(p)).collect::<Vec<_>>(),
                "members": x.members.iter().map(|p| text(p)).collect::<Vec<_>>(),
                "notes": x.notes,
            })).collect();
            println!("{}", serde_json::json!({
                "groups": groups,
                "singles": g.singles.iter().map(|p| text(p)).collect::<Vec<_>>(),
                "warnings": g.warnings,
            }));
        }
        Err(e) => println!("err {}: {}", e.kind.python_name(), e.message.replace('\n', " ")),
    }
}
