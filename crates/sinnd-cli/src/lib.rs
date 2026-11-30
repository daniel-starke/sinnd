//! Support shared by the SiNND command-line apps: argument parsing, `-D` values, diagnostic
//! printing, input/output files and the host trait over them, module loading from the file system
//! and exit codes.

#![forbid(unsafe_code)]

pub mod defines;
pub mod exit;
pub mod files;
pub mod getopt;
pub mod host;
pub mod loader;
pub mod report;
pub mod usage;

pub use exit::ExitCode;
pub use files::{IoError, read_input, write_output};
pub use host::Host;
pub use loader::{FileSystemLoader, root_path};
pub use report::print_diagnostics;
