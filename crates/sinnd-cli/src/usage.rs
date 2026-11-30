//! Option tables of the apps: one table gives both the [`getopt`](crate::getopt) configuration
//! and the `--help` text, so the two cannot drift apart. Also the `--version` text and the
//! message for an invalid command line.

use crate::getopt::{Arg, Config};
use std::fmt::{self, Write};

/// Version of the workspace, shared by all apps.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Argument of an option, with its name as shown in the help text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgSpec {
	None,
	Required(&'static str),
	Optional(&'static str),
}

/// One option of an app.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OptionSpec {
	pub short: Option<char>,
	/// Long name without the leading `--`; empty for a short-only option.
	pub long: &'static str,
	pub arg: ArgSpec,
	/// One-line description, lower case without a final period.
	pub help: &'static str,
}

/// `-h`/`--help`, the same in every app.
pub const HELP: OptionSpec = OptionSpec {
	short: Some('h'),
	long: "help",
	arg: ArgSpec::None,
	help: "print this help and exit",
};

/// `-V`/`--version`, the same in every app.
pub const VERSION_OPTION: OptionSpec = OptionSpec {
	short: Some('V'),
	long: "version",
	arg: ArgSpec::None,
	help: "print the version and exit",
};

impl OptionSpec {
	/// Returns the parser configuration of this option.
	pub fn config(&self) -> Config {
		let arg = match self.arg {
			ArgSpec::None => Arg::None,
			ArgSpec::Required(_) => Arg::Required,
			ArgSpec::Optional(_) => Arg::Optional,
		};
		Config::new(self.short.unwrap_or('\0'), self.long, arg)
	}

	/// Returns `true` if the parsed option `config` is this option.
	///
	/// @param[in] config - option returned by the parser
	pub fn matches(&self, config: &Config) -> bool {
		config.short == self.short.unwrap_or('\0') && config.long == self.long
	}

	/// Returns the left column of the help text, e.g. `-o, --output <file>`.
	fn synopsis(&self) -> String {
		let mut res = match self.short {
			Some(short) if self.long.is_empty() => format!("-{short}"),
			Some(short) => format!("-{short}, --{}", self.long),
			None => format!("    --{}", self.long),
		};
		match self.arg {
			ArgSpec::None => {}
			ArgSpec::Required(name) => {
				let _ = write!(res, " <{name}>");
			}
			ArgSpec::Optional(name) => {
				let _ = write!(res, " [<{name}>]");
			}
		}
		res
	}
}

/// Returns the parser configuration of all `options`.
///
/// @param[in] options - option table of the app
pub fn configs(options: &[OptionSpec]) -> Vec<Config> {
	options.iter().map(OptionSpec::config).collect()
}

/// Returns the `--help` text.
///
/// @param[in] app - name of the app
/// @param[in] usages - argument synopses, e.g. `[options] <file>...`
/// @param[in] description - what the app does, one or more lines
/// @param[in] options - option table of the app
pub fn help_text(app: &str, usages: &[&str], description: &str, options: &[OptionSpec]) -> String {
	let mut res = String::new();
	for (i, usage) in usages.iter().enumerate() {
		let prefix = if i == 0 { "usage:" } else { "      " };
		let _ = writeln!(res, "{prefix} {app} {usage}");
	}
	let _ = writeln!(res, "\n{}", description.trim_end());
	if !options.is_empty() {
		let synopses: Vec<String> = options.iter().map(OptionSpec::synopsis).collect();
		let width = synopses.iter().map(|s| s.chars().count()).max().unwrap_or(0);
		res.push_str("\noptions:\n");
		for (synopsis, option) in synopses.iter().zip(options) {
			let pad = width.saturating_sub(synopsis.chars().count());
			let _ = writeln!(res, "  {synopsis}{:pad$}  {}", "", option.help);
		}
	}
	res
}

/// Returns the `--version` text.
///
/// @param[in] app - name of the app
pub fn version_text(app: &str) -> String {
	format!("{app} {VERSION}\n")
}

/// Returns the message for an invalid command line, which goes to stderr before exiting with
/// [`ExitCode::CommandLine`](crate::ExitCode::CommandLine).
///
/// @param[in] app - name of the app
/// @param[in] message - what is wrong
pub fn command_line_error(app: &str, message: impl fmt::Display) -> String {
	format!("{app}: error: {message}\ntry `{app} --help` for more information\n")
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::getopt::{Command, Parser};

	const OUTPUT: OptionSpec = OptionSpec {
		short: Some('o'),
		long: "output",
		arg: ArgSpec::Required("file"),
		help: "write the result to <file>",
	};
	const OPSET: OptionSpec = OptionSpec {
		short: None,
		long: "opset",
		arg: ArgSpec::Optional("n"),
		help: "opset version",
	};
	const WARN: OptionSpec =
		OptionSpec { short: Some('W'), long: "", arg: ArgSpec::Required("kind"), help: "warnings" };

	#[test]
	fn help_text_aligns_options() {
		let text = help_text(
			"sinnd-x",
			&["[options] <file>", "--help"],
			"Does things.\n",
			&[HELP, VERSION_OPTION, OUTPUT, OPSET, WARN],
		);
		let expected = concat!(
			"usage: sinnd-x [options] <file>\n",
			"       sinnd-x --help\n",
			"\n",
			"Does things.\n",
			"\n",
			"options:\n",
			"  -h, --help           print this help and exit\n",
			"  -V, --version        print the version and exit\n",
			"  -o, --output <file>  write the result to <file>\n",
			"      --opset [<n>]    opset version\n",
			"  -W <kind>            warnings\n",
		);
		assert_eq!(text, expected);
	}

	#[test]
	fn configs_parse_and_match() {
		let options = [HELP, OUTPUT, OPSET, WARN];
		let args = ["-o", "x.svg", "--opset=17", "-W", "error", "-h", "in.sinnd"];
		let mut parser = Parser::new(configs(&options), args.into_iter());
		let mut seen = Vec::new();
		loop {
			match parser.next_opt().unwrap() {
				Command::Opt(config, value) => {
					let spec = options.iter().find(|spec| spec.matches(config)).unwrap();
					seen.push((spec.long, spec.short, value));
				}
				Command::Rest(rest) => {
					assert_eq!(rest, vec!["in.sinnd"]);
					break;
				}
			}
		}
		assert_eq!(
			seen,
			vec![
				("output", Some('o'), Some("x.svg".to_owned())),
				("opset", None, Some("17".to_owned())),
				("", Some('W'), Some("error".to_owned())),
				("help", Some('h'), None),
			]
		);
	}

	#[test]
	fn version_and_error_texts() {
		assert_eq!(version_text("sinnd-check"), format!("sinnd-check {VERSION}\n"));
		assert_eq!(
			command_line_error("sinnd-check", "unknown option `-x`"),
			"sinnd-check: error: unknown option `-x`\ntry `sinnd-check --help` for more information\n"
		);
	}
}
