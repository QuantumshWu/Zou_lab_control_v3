//! `zlc-mcp`: what an AI client starts to reach the experiments that its
//! installation of ZLC runs (mcp.rs); it never starts one.
//! `zlc-mcp --client-config claude|codex` prints what the client is to be told of it.
fn main() {
    let mut args = std::env::args().skip(1);
    match (args.next().as_deref(), args.next()) {
        (None, _) => if let Err(error) = zlc_bus::mcp::serve_stdio() { eprintln!("zlc-mcp: {error}"); std::process::exit(1); },
        (Some("--client-config"), Some(client)) => match zlc_bus::mcp::client_config(&client) {
            Ok(text) => println!("{text}"),
            Err(error) => { eprintln!("zlc-mcp: {error}"); std::process::exit(2); }
        },
        _ => { eprintln!("Usage: zlc-mcp [--client-config claude|codex]"); std::process::exit(2); }
    }
}
