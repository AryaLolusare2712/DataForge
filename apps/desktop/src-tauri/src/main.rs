#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    if let Some(code) = dataforge_desktop_lib::cli_fast::maybe_run_cli() {
        std::process::exit(code);
    }
    dataforge_desktop_lib::run();
}
