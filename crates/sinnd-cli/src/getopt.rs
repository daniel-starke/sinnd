//! # Command-line argument parser.
//!
//! - **Author:** Daniel Starke
//! - **Copyright:** Copyright 2026 Daniel Starke
//! - **Date:** 2026-02-24
//! - **Version:** 2026-11-28
//!
//! Options and positional arguments may be mixed. Positional arguments are collected and returned
//! together with everything after `--` as [`Command::Rest`] once all options are parsed. A lone `-`
//! is a positional argument (stdin or stdout by convention).

use sinnd::text::tst::SymbolMap;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
	None,
	Optional,
	Required,
}

/// Error types that can occur during command-line parsing
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
	/// Command requires an option but none was provided.
	MissingArgument(String),
	/// Unknown command was provided.
	InvalidCommand(String),
	/// Command takes no argument but one was given as `--name=value`.
	UnexpectedArgument(String),
}

#[derive(Debug, Clone)]
pub struct Config {
	pub short: char,
	pub long: String,
	pub arg: Arg,
}

type Args<'a> = Box<dyn Iterator<Item = String> + 'a>;

pub struct Parser<'a> {
	opts: Vec<Config>,
	args: Args<'a>,
	syms: SymbolMap<usize>,
	/// Argument with combined short commands and the byte index of the next one in it.
	short: Option<(String, usize)>,
	/// Positional arguments seen so far.
	positional: Vec<String>,
}

#[derive(Debug, Clone)]
pub enum Command<'a> {
	Opt(&'a Config, Option<String>),
	Rest(Vec<String>),
}

impl fmt::Display for Error {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Error::MissingArgument(cmd) => write!(f, "missing argument for option `{cmd}`"),
			Error::InvalidCommand(cmd) => write!(f, "unknown option `{cmd}`"),
			Error::UnexpectedArgument(cmd) => write!(f, "option `{cmd}` takes no argument"),
		}
	}
}

impl std::error::Error for Error {}

impl Config {
	pub fn new(short: char, long: &str, arg: Arg) -> Self {
		Config { short, long: long.to_string(), arg }
	}

	pub fn new_short(short: char, arg: Arg) -> Self {
		Config { short, long: "".to_owned(), arg }
	}

	pub fn new_long(long: &str, arg: Arg) -> Self {
		Config { short: '\0', long: long.to_string(), arg }
	}
}

impl<'a> Parser<'a> {
	pub fn new(opts: Vec<Config>, args: impl Iterator<Item = impl Into<String> + 'a> + 'a) -> Self {
		let mut syms = SymbolMap::new();
		for (i, o) in opts.iter().enumerate() {
			if o.short != '\0' {
				syms.add(&format!("-{}", o.short), i);
			}
			if !o.long.is_empty() {
				syms.add(&format!("--{}", o.long), i);
			}
		}
		Parser {
			opts,
			args: Box::new(args.map(Into::into)),
			syms,
			short: None,
			positional: Vec::new(),
		}
	}

	/// Parses a single command. Returns [`Command::Rest`] with all positional arguments once the
	/// arguments are exhausted or `--` is reached, and an empty [`Command::Rest`] afterwards.
	pub fn next_opt(&mut self) -> Result<Command<'_>, Error> {
		loop {
			// subsequent combined short command
			if let Some((arg, index)) = self.short.take() {
				let Some(ch) = arg.get(index..).and_then(|s| s.chars().next()) else {
					continue;
				};
				let name = format!("-{ch}");
				self.short = Some((arg, index + ch.len_utf8()));
				if ch == '-' {
					return Err(Error::InvalidCommand(name));
				}
				let idx = self
					.syms
					.get(name.as_bytes())
					.ok_or_else(|| Error::InvalidCommand(name.clone()))?;
				return self.command(idx, &name, None);
			}
			let Some(arg) = self.args.next() else {
				return Ok(Command::Rest(std::mem::take(&mut self.positional)));
			};
			if arg == "--" {
				let mut rest = std::mem::take(&mut self.positional);
				rest.extend(self.args.by_ref());
				return Ok(Command::Rest(rest));
			}
			if let Some(long) = arg.strip_prefix("--") {
				let (name, value) = match long.split_once('=') {
					Some((name, value)) => (format!("--{name}"), Some(value.to_owned())),
					None => (arg.clone(), None),
				};
				let idx = self
					.syms
					.get(name.as_bytes())
					.ok_or_else(|| Error::InvalidCommand(name.clone()))?;
				return self.command(idx, &name, value);
			}
			if arg.len() > 1 && arg.starts_with('-') {
				// combined short commands start after the leading `-`
				self.short = Some((arg, 1));
				continue;
			}
			self.positional.push(arg);
		}
	}

	/// Parses a single argument. Useful for multi-argument commands.
	pub fn next_arg(&mut self) -> Option<String> {
		self.args.next()
	}

	/// Returns the command of the option with index `idx` and its argument. `value` is an argument
	/// given inline as `--name=value`; otherwise a required or optional argument is the next one.
	fn command(
		&mut self,
		idx: usize,
		name: &str,
		value: Option<String>,
	) -> Result<Command<'_>, Error> {
		let cmd = self.opts.get(idx).ok_or_else(|| Error::InvalidCommand(name.to_owned()))?;
		match (&cmd.arg, value) {
			(Arg::None, None) => Ok(Command::Opt(cmd, None)),
			(Arg::None, Some(_)) => Err(Error::UnexpectedArgument(name.to_owned())),
			(_, Some(value)) => Ok(Command::Opt(cmd, Some(value))),
			(Arg::Optional, None) => Ok(Command::Opt(cmd, self.args.next())),
			(Arg::Required, None) => match self.args.next() {
				Some(x) => Ok(Command::Opt(cmd, Some(x))),
				None => Err(Error::MissingArgument(name.to_owned())),
			},
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	// empty / no-arg cases
	#[test]
	fn no_args_returns_rest_empty() {
		let args: &[&str] = &[];
		let mut p = Parser::new(vec![], args.iter().copied());
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest"),
		}
	}

	#[test]
	fn next_after_exhaustion_returns_rest() {
		let args: &[&str] = &[];
		let mut p = Parser::new(vec![], args.iter().copied());
		assert!(matches!(p.next_opt().unwrap(), Command::Rest(_)));
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest"),
		}
	}

	// Arg::None
	#[test]
	fn short_flag() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["-v"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
	}

	#[test]
	fn long_flag() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["--verbose"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!("verbose", cfg.long),
			_ => panic!("expected Command::Opt with None"),
		}
	}

	#[test]
	fn multiple_flags() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('q', "quiet", Arg::None)];
		let mut p = Parser::new(opts, vec!["-v", "-q"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('q', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest"),
		}
	}

	#[test]
	fn combined_flags() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('q', "quiet", Arg::None)];
		let mut p = Parser::new(opts, vec!["-vq"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('q', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest"),
		}
	}

	#[test]
	fn combined_flags_non_ascii() {
		let opts = vec![Config::new_short('ä', Arg::None), Config::new_short('v', Arg::None)];
		let mut p = Parser::new(opts, vec!["-äv", "-ö"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('ä', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		assert_eq!(Error::InvalidCommand("-ö".to_string()), p.next_opt().unwrap_err());
	}

	// Arg::Optional
	#[test]
	fn optional_arg_present() {
		let opts = vec![Config::new('o', "output", Arg::Optional)];
		let mut p = Parser::new(opts, vec!["-o", "file.txt"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('o', cfg.short);
				assert_eq!("file.txt", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
	}

	#[test]
	fn optional_arg_absent() {
		let opts = vec![Config::new('o', "output", Arg::Optional)];
		let mut p = Parser::new(opts, vec!["-o"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('o', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
	}

	#[test]
	fn optional_arg_long_present() {
		let opts = vec![Config::new('o', "output", Arg::Optional)];
		let mut p = Parser::new(opts, vec!["--output", "result.bin"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!("output", cfg.long);
				assert_eq!("result.bin", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
	}

	#[test]
	fn optional_arg_long_absent() {
		let opts = vec![Config::new('o', "output", Arg::Optional)];
		let mut p = Parser::new(opts, vec!["--output"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!("output", cfg.long),
			_ => panic!("expected Command::Opt with None"),
		}
	}

	#[test]
	fn optional_arg_combined_present() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('o', "output", Arg::Optional)];
		let mut p = Parser::new(opts, vec!["-vo", "file.txt"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('o', cfg.short);
				assert_eq!("file.txt", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest"),
		}
	}

	#[test]
	fn optional_arg_combined_absent() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('o', "output", Arg::Optional)];
		let mut p = Parser::new(opts, vec!["-vo"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('o', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest"),
		}
	}

	// Arg::Required
	#[test]
	fn required_arg_present() {
		let opts = vec![Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-f", "data.csv"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('f', cfg.short);
				assert_eq!("data.csv", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
	}

	#[test]
	fn required_arg_missing() {
		let opts = vec![Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-f"].into_iter());
		assert_eq!(Error::MissingArgument("-f".to_string()), p.next_opt().unwrap_err());
	}

	#[test]
	fn required_arg_long_present() {
		let opts = vec![Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["--file", "notes.txt"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!("file", cfg.long);
				assert_eq!("notes.txt", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
	}

	#[test]
	fn required_arg_long_missing() {
		let opts = vec![Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["--file"].into_iter());
		assert_eq!(Error::MissingArgument("--file".to_string()), p.next_opt().unwrap_err());
	}

	#[test]
	fn required_arg_combined_present() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-vf", "data.csv"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('f', cfg.short);
				assert_eq!("data.csv", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
	}

	#[test]
	fn required_arg_combined_missing() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-vf"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		assert_eq!(Error::MissingArgument("-f".to_string()), p.next_opt().unwrap_err());
	}

	#[test]
	fn required_arg_combined_present_cmd() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-vf", "--command"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('f', cfg.short);
				assert_eq!("--command", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
	}

	#[test]
	fn required_arg_combined_multiple_present() {
		let opts =
			vec![Config::new('v', "verbose", Arg::None), Config::new('f', "file", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-vff", "file0.txt", "file1.txt"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('f', cfg.short);
				assert_eq!("file0.txt", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('f', cfg.short);
				assert_eq!("file1.txt", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
	}

	// `--long=value`
	#[test]
	fn long_with_inline_value() {
		let opts = vec![
			Config::new('o', "output", Arg::Required),
			Config::new_long("opset", Arg::Optional),
			Config::new('v', "verbose", Arg::None),
		];
		let mut p = Parser::new(
			opts,
			vec!["--output=a=b.svg", "--opset=", "--verbose=yes", "--out=x"].into_iter(),
		);
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!("output", cfg.long);
				assert_eq!("a=b.svg", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!("opset", cfg.long);
				assert_eq!("", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
		assert_eq!(Error::UnexpectedArgument("--verbose".to_string()), p.next_opt().unwrap_err());
		assert_eq!(Error::InvalidCommand("--out".to_string()), p.next_opt().unwrap_err());
	}

	// "--" separator handling
	#[test]
	fn double_dash_with_arg() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["--", "positional", "-v", "..."].into_iter());
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert_eq!(vec!["positional", "-v", "..."], v),
			_ => panic!("expected Command::Rest for '--' separator"),
		}
	}

	#[test]
	fn single_dash_is_positional() {
		let opts = vec![Config::new('o', "output", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-", "-o", "-", "more"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('o', cfg.short);
				assert_eq!("-", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert_eq!(vec!["-", "more"], v),
			_ => panic!("expected Command::Rest"),
		}
	}

	#[test]
	fn double_dash_without_arg() {
		let mut p = Parser::new(vec![], vec!["--"].into_iter());
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest for '--' with no args"),
		}
	}

	#[test]
	fn single_dash_in_combined() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["-v-", "stdin", "more"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		assert_eq!(Error::InvalidCommand("--".to_string()), p.next_opt().unwrap_err());
	}

	// multiple arguments
	#[test]
	fn required_two_args() {
		let opts = vec![Config::new('c', "convert", Arg::Required)];
		let mut p = Parser::new(opts, vec!["-c", "from", "to"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('c', cfg.short);
				assert_eq!("from", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
		match p.next_arg() {
			Some(val) => assert_eq!("to", val),
			_ => panic!("expected second value"),
		}
	}

	// positional arguments
	#[test]
	fn positional_arg() {
		let mut p = Parser::new(vec![], vec!["stdin", "more"].into_iter());
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert_eq!(vec!["stdin", "more"], v),
			_ => panic!("expected Command::Rest"),
		}
	}

	#[test]
	fn positional_arg_after_flag() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["-v", "stdin", "more"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!("verbose", cfg.long),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert_eq!(vec!["stdin", "more"], v),
			_ => panic!("expected Command::Rest"),
		}
	}

	#[test]
	fn options_after_positional_args() {
		let opts = vec![Config::new('o', "output", Arg::Required)];
		let mut p =
			Parser::new(opts, vec!["in.sinnd", "-o", "out.svg", "x", "--", "-o"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(val)) => {
				assert_eq!('o', cfg.short);
				assert_eq!("out.svg", val);
			}
			_ => panic!("expected Command::Opt with value"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert_eq!(vec!["in.sinnd", "x", "-o"], v),
			_ => panic!("expected Command::Rest"),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!("expected Command::Rest"),
		}
	}

	// error cases
	#[test]
	fn invalid_command_short() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["-x"].into_iter());
		assert_eq!(Error::InvalidCommand("-x".to_string()), p.next_opt().unwrap_err());
	}

	#[test]
	fn invalid_command_long() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["--unknown"].into_iter());
		assert_eq!(Error::InvalidCommand("--unknown".to_string()), p.next_opt().unwrap_err());
	}

	#[test]
	fn invalid_command_long_prefix() {
		let opts = vec![Config::new('v', "verbose", Arg::None)];
		let mut p = Parser::new(opts, vec!["--verb", "--verbosely"].into_iter());
		assert_eq!(Error::InvalidCommand("--verb".to_string()), p.next_opt().unwrap_err());
		assert_eq!(Error::InvalidCommand("--verbosely".to_string()), p.next_opt().unwrap_err());
	}

	#[test]
	fn error_messages() {
		assert_eq!(
			Error::MissingArgument("-o".into()).to_string(),
			"missing argument for option `-o`"
		);
		assert_eq!(Error::InvalidCommand("-x".into()).to_string(), "unknown option `-x`");
		assert_eq!(
			Error::UnexpectedArgument("--help".into()).to_string(),
			"option `--help` takes no argument"
		);
	}

	// short-only / long-only configurations
	#[test]
	fn short_only() {
		let opts = vec![Config::new('s', "", Arg::None)];
		let mut p = Parser::new(opts, vec!["-s"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('s', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
	}

	#[test]
	fn long_only() {
		let opts = vec![Config::new_long("sync", Arg::None)];
		let mut p = Parser::new(opts, vec!["--sync"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!("sync", cfg.long),
			_ => panic!("expected Command::Opt with None"),
		}
	}

	#[test]
	fn short_only_with_invalid_long() {
		let opts = vec![Config::new_short('s', Arg::None)];
		let mut p = Parser::new(opts, vec!["--sync"].into_iter());
		assert_eq!(Error::InvalidCommand("--sync".to_string()), p.next_opt().unwrap_err());
	}

	// mixed sequence
	#[test]
	fn mixed_flags_and_params() {
		let opts = vec![
			Config::new('v', "verbose", Arg::None),
			Config::new('n', "count", Arg::Optional),
			Config::new('o', "output", Arg::Required),
		];
		let mut p = Parser::new(opts, vec!["-v", "-n", "5", "--output", "out.txt"].into_iter());
		match p.next_opt().unwrap() {
			Command::Opt(cfg, None) => assert_eq!('v', cfg.short),
			_ => panic!("expected Command::Opt with None"),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(v)) => {
				assert_eq!('n', cfg.short);
				assert_eq!("5", v);
			}
			_ => panic!(),
		}
		match p.next_opt().unwrap() {
			Command::Opt(cfg, Some(v)) => {
				assert_eq!("output", cfg.long);
				assert_eq!("out.txt", v);
			}
			_ => panic!(),
		}
		match p.next_opt().unwrap() {
			Command::Rest(v) => assert!(v.is_empty()),
			_ => panic!(),
		}
	}

	#[test]
	fn config_new_fields() {
		let c = Config::new('x', "example", Arg::Required);
		assert_eq!('x', c.short);
		assert_eq!("example", c.long);
		assert_eq!(Arg::Required, c.arg);
		let c = Config::new_short('y', Arg::None);
		assert_eq!('y', c.short);
		assert_eq!("", c.long);
		assert_eq!(Arg::None, c.arg);
		let c = Config::new_long("final", Arg::Optional);
		assert_eq!('\0', c.short);
		assert_eq!("final", c.long);
		assert_eq!(Arg::Optional, c.arg);
	}

	#[test]
	fn random_arguments_never_panic() {
		// linear congruential generator, constants of Knuth's MMIX
		let mut state = 0x9E37_79B9_7F4A_7C15_u64;
		let mut next = |n: usize| {
			state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
			usize::try_from(state >> 33).unwrap_or(0) % n
		};
		let pieces = ["-", "--", "v", "o", "x", "=", "out", "ä", "→", "\u{0}", " "];
		let iterations = std::env::var("RANDOM_ITERATIONS")
			.ok()
			.and_then(|v| v.parse::<usize>().ok())
			.unwrap_or(5_000);
		for _ in 0..iterations {
			let args: Vec<String> = (0..next(6))
				.map(|_| (0..next(5)).map(|_| pieces[next(pieces.len())]).collect())
				.collect();
			let opts = vec![
				Config::new('v', "verbose", Arg::None),
				Config::new('o', "out", Arg::Required),
				Config::new_long("x", Arg::Optional),
			];
			let mut p = Parser::new(opts, args.clone().into_iter());
			// every call consumes at least one character, so this many calls reach the end
			let limit = args.iter().map(|a| a.len() + 1).sum::<usize>() + 2;
			let mut finished = false;
			for _ in 0..limit {
				if let Ok(Command::Rest(_)) = p.next_opt() {
					finished = true;
					break;
				}
			}
			assert!(finished, "{args:?}");
		}
	}
}
