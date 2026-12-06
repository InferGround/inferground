//! ig-cli-v41f entry point. Argument handling and the module tree live in the library
//! (`ds41f_cli::cli_main`, `src/lib.rs`), so the CLI and the serving adapter share one
//! compiled crate and one set of process-wide state.

fn main() -> std::process::ExitCode {
    ds41f_cli::cli_main()
}
