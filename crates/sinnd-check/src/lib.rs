//! Validator app `sinnd-check`: parses, resolves and elaborates SiNND files and reports diagnostics.
//!
//! Every file on the command line is a root file (spec §4). It is loaded with its imports, checked
//! (static semantics, shapes) and its models are elaborated: the model `-m` names, else every model
//! of the file in source order. A file without models is a library and is only checked. Each stage
//! runs only if the ones before it found no errors, so there are no follow-up errors.
//!
//! The files of `--rewrite` are loaded with each root file and their rules are checked; `--dump
//! graph` prints the graph rewritten with them (spec §15.3).
//!
//! The logic runs over a [`Host`] that reads and writes files, so tests need no processes.

#![forbid(unsafe_code)]

use sinnd::ast::DefinitionKind;
use sinnd::ast::dump::dump as dump_ast;
use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::format::{FormatSource, format};
use sinnd::graph::dump::dump as dump_graph;
use sinnd::modules::{DefinitionId, Program, load_program_with};
use sinnd::parser::parse;
use sinnd::rewrite::{collect_rules, rewrite};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd::view::dump::{Detail, dump as dump_definitions};
pub use sinnd_cli::Host;
use sinnd_cli::defines::{check_define, parse_defines};
use sinnd_cli::files::STDIO;
use sinnd_cli::getopt::{Command, Parser};
use sinnd_cli::usage::{self, ArgSpec, HELP, OptionSpec, VERSION_OPTION};
use sinnd_cli::{ExitCode, IoError, root_path};
use std::fmt::Write;

/// Name of the app in messages.
pub const APP: &str = "sinnd-check";

/// Result of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
	pub exit: ExitCode,
	/// Text for stderr: diagnostics and error messages.
	pub stderr: String,
}

const MODEL: OptionSpec = OptionSpec {
	short: Some('m'),
	long: "model",
	arg: ArgSpec::Required("name"),
	help: "elaborate only the model <name> of each file",
};
const DEFINE: OptionSpec = OptionSpec {
	short: Some('D'),
	long: "",
	arg: ArgSpec::Required("name=value"),
	help: "set a hyper-parameter of the model (a static expression)",
};
const WARNINGS: OptionSpec = OptionSpec {
	short: Some('W'),
	long: "",
	arg: ArgSpec::Required("error"),
	help: "`-W error` turns warnings into errors",
};
const DUMP: OptionSpec = OptionSpec {
	short: None,
	long: "dump",
	arg: ArgSpec::Required("form"),
	help: "print the `ast`, `definition` views or elaborated `graph` (repeatable)",
};
const DETAIL: OptionSpec = OptionSpec {
	short: None,
	long: "detail",
	arg: ArgSpec::Required("level"),
	help: "`--dump definition` shows `brief`, `normal` (default) or `full` (with ops)",
};
const FORMAT: OptionSpec = OptionSpec {
	short: None,
	long: "format",
	arg: ArgSpec::None,
	help: "print the formatted file after checking that it parses to the same AST",
};
const OUTPUT: OptionSpec = OptionSpec {
	short: Some('o'),
	long: "output",
	arg: ArgSpec::Required("file"),
	help: "write the dumps or the formatted text to <file> instead of stdout",
};

const REWRITE: OptionSpec = OptionSpec {
	short: None,
	long: "rewrite",
	arg: ArgSpec::Required("file"),
	help: "apply the `@rewrite` rules of <file> to `--dump graph` (repeatable)",
};

const OPTIONS: [OptionSpec; 10] =
	[HELP, VERSION_OPTION, MODEL, DEFINE, WARNINGS, DUMP, DETAIL, FORMAT, OUTPUT, REWRITE];

const DESCRIPTION: &str =
	"Validates SiNND files: loads each file with its imports, checks it and elaborates its models
(the one -m names, else all of them). Diagnostics go to stderr. A file `-` is stdin.
Exit codes: 0 success, 1 errors in the input, 2 invalid command line, 3 I/O failure.
";

/// A form of `--dump`, in output order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum DumpForm {
	Ast,
	Definition,
	Graph,
}

/// The parsed command line of a check.
#[derive(Debug, Clone, Default)]
struct Options {
	files: Vec<String>,
	model: Option<String>,
	/// `-D` arguments as given, `name=value`.
	defines: Vec<String>,
	warnings_as_errors: bool,
	/// Sorted, without duplicates.
	dumps: Vec<DumpForm>,
	detail: Option<Detail>,
	format: bool,
	output: Option<String>,
	/// The files of `--rewrite`, in command-line order.
	rewrite: Vec<String>,
}

/// What the command line asks for.
enum Request {
	Help,
	Version,
	Check(Options),
}

/// Runs `sinnd-check` with the arguments `args` (without the program name).
///
/// @param[in] args - command-line arguments
/// @param[in,out] host - file access
pub fn run(args: Vec<String>, host: &mut dyn Host) -> Outcome {
	let request = match parse_args(args) {
		Ok(request) => request,
		Err(message) => return Outcome { exit: ExitCode::CommandLine, stderr: message },
	};
	let text = match request {
		Request::Help => usage::help_text(APP, &["[options] <file>..."], DESCRIPTION, &OPTIONS),
		Request::Version => usage::version_text(APP),
		Request::Check(options) => return check(&options, host),
	};
	match host.write(STDIO, text.as_bytes()) {
		Ok(()) => Outcome { exit: ExitCode::Success, stderr: String::new() },
		Err(error) => Outcome { exit: ExitCode::Io, stderr: io_message(&error) },
	}
}

fn command_line_error(message: impl std::fmt::Display) -> String {
	usage::command_line_error(APP, message)
}

fn parse_args(args: Vec<String>) -> Result<Request, String> {
	let mut options = Options::default();
	let mut parser = Parser::new(usage::configs(&OPTIONS), args.into_iter());
	loop {
		let command = parser.next_opt().map_err(command_line_error)?;
		let (config, value) = match command {
			Command::Opt(config, value) => (config, value.unwrap_or_default()),
			Command::Rest(rest) => {
				options.files = rest;
				break;
			}
		};
		if HELP.matches(config) {
			return Ok(Request::Help);
		} else if VERSION_OPTION.matches(config) {
			return Ok(Request::Version);
		} else if MODEL.matches(config) {
			options.model = Some(value);
		} else if DEFINE.matches(config) {
			check_define(APP, &value)?;
			options.defines.push(value);
		} else if WARNINGS.matches(config) {
			if value != "error" {
				return Err(command_line_error(format!(
					"unknown warning setting `{value}`; only `-W error` is supported"
				)));
			}
			options.warnings_as_errors = true;
		} else if DUMP.matches(config) {
			let form = match value.as_str() {
				"ast" => DumpForm::Ast,
				"definition" => DumpForm::Definition,
				"graph" => DumpForm::Graph,
				_ => {
					return Err(command_line_error(format!(
						"unknown dump form `{value}`; expected `ast`, `definition` or `graph`"
					)));
				}
			};
			if !options.dumps.contains(&form) {
				options.dumps.push(form);
			}
		} else if DETAIL.matches(config) {
			let Some(detail) = Detail::from_name(&value) else {
				return Err(command_line_error(format!(
					"unknown detail level `{value}`; expected `brief`, `normal` or `full`"
				)));
			};
			options.detail = Some(detail);
		} else if FORMAT.matches(config) {
			options.format = true;
		} else if OUTPUT.matches(config) {
			options.output = Some(value);
		} else if REWRITE.matches(config) {
			options.rewrite.push(value);
		}
	}
	options.dumps.sort();
	if options.files.is_empty() {
		return Err(command_line_error("no input file"));
	}
	if options.detail.is_some() && !options.dumps.contains(&DumpForm::Definition) {
		return Err(command_line_error("`--detail` needs `--dump definition`"));
	}
	if options.format && !options.dumps.is_empty() {
		return Err(command_line_error("`--format` and `--dump` exclude each other"));
	}
	if options.output.is_some() && !options.format && options.dumps.is_empty() {
		return Err(command_line_error("`-o` needs `--dump` or `--format`"));
	}
	Ok(Request::Check(options))
}

fn io_message(error: &IoError) -> String {
	format!("{APP}: error: {error}\n")
}

/// How a file went.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Status {
	Ok,
	Errors,
	Io,
}

fn check(options: &Options, host: &mut dyn Host) -> Outcome {
	let mut stderr = String::new();
	let mut output = String::new();
	let mut status = Status::Ok;
	let headers = options.files.len() > 1;
	let mut rule_files = Vec::with_capacity(options.rewrite.len());
	for path in &options.rewrite {
		match host.read(path) {
			Ok(content) => rule_files.push((root_path(path), content)),
			Err(error) => {
				stderr.push_str(&io_message(&error));
				return Outcome { exit: ExitCode::Io, stderr };
			}
		}
	}
	for path in &options.files {
		if headers && (options.format || !options.dumps.is_empty()) {
			let _ = writeln!(output, "==> {path} <==");
		}
		let checked = check_file(path, options, &rule_files, host, &mut output, &mut stderr);
		status = status.max(checked);
	}
	let target = options.output.as_deref().unwrap_or(STDIO);
	if (options.format || !options.dumps.is_empty())
		&& let Err(error) = host.write(target, output.as_bytes())
	{
		stderr.push_str(&io_message(&error));
		status = Status::Io;
	}
	let exit = match status {
		Status::Ok => ExitCode::Success,
		Status::Errors => ExitCode::InputErrors,
		Status::Io => ExitCode::Io,
	};
	Outcome { exit, stderr }
}

/// Checks one root file with the rule files `rule_files` (path and content), appends its dumps or
/// formatted text to `output` and its diagnostics to `stderr`.
fn check_file(
	path: &str,
	options: &Options,
	rule_files: &[(String, Vec<u8>)],
	host: &mut dyn Host,
	output: &mut String,
	stderr: &mut String,
) -> Status {
	let content = match host.read(path) {
		Ok(content) => content,
		Err(error) => {
			stderr.push_str(&io_message(&error));
			return Status::Io;
		}
	};
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	diagnostics.set_warnings_as_errors(options.warnings_as_errors);
	let (program, rule_modules) = load_program_with(
		&root_path(path),
		content,
		rule_files.to_vec(),
		host.loader(),
		&mut map,
		&mut diagnostics,
	);
	let mut formatter_failed = false;
	// syntax and import errors would give follow-up errors in the later stages
	if !diagnostics.has_errors() {
		if options.dumps.contains(&DumpForm::Ast)
			&& let Some(root) = program.module(program.root())
		{
			output.push_str(&dump_ast(&root.parsed.file));
		}
		if options.format {
			match format_root(&program, &map) {
				Ok(formatted) => output.push_str(&formatted),
				Err(message) => {
					stderr.push_str(&message);
					formatter_failed = true;
				}
			}
		}
		let semantics = check_program(&program, &mut diagnostics);
		if !diagnostics.has_errors() {
			check_shapes(&program, &semantics, &mut diagnostics);
		}
		let rules = match diagnostics.has_errors() {
			false => collect_rules(&program, &rule_modules, &mut diagnostics),
			true => Default::default(),
		};
		if !diagnostics.has_errors() {
			if options.dumps.contains(&DumpForm::Definition) {
				let detail = options.detail.unwrap_or_default();
				output.push_str(&dump_definitions(
					&program,
					&semantics,
					&map,
					program.root(),
					detail,
				));
			}
			let overrides = parse_defines(&options.defines, &mut map, &mut diagnostics);
			for model in models(&program, options.model.as_deref(), &mut diagnostics) {
				let graph = elaborate(&program, &semantics, model, &overrides, &mut diagnostics);
				// `-W error` raised warnings of the elaboration after the graph was built
				if let Some(mut graph) = graph.filter(|_| !diagnostics.has_errors())
					&& options.dumps.contains(&DumpForm::Graph)
				{
					rewrite(&program, &semantics, &rules, &mut graph);
					output.push_str(&dump_graph(&graph, &program));
				}
			}
		}
	}
	stderr.push_str(&render_all(&map, &diagnostics));
	if diagnostics.has_errors() || formatter_failed { Status::Errors } else { Status::Ok }
}

/// Returns the models to elaborate: the one `-m` names (an error if there is none), else every
/// model of the root file in source order.
fn models(
	program: &Program,
	name: Option<&str>,
	diagnostics: &mut Diagnostics,
) -> Vec<DefinitionId> {
	if name.is_some() {
		return program.select_model(name, diagnostics).into_iter().collect();
	}
	let root = program.root();
	let count = program.module(root).map_or(0, |module| module.parsed.file.definitions.len());
	(0..count)
		.map(|index| DefinitionId { module: root, index })
		.filter(|&id| program.definition(id).is_some_and(|d| d.kind == DefinitionKind::Model))
		.collect()
}

/// Formats the root file and checks that the result parses to the same AST.
fn format_root(program: &Program, map: &SourceMap) -> Result<String, String> {
	let Some(root) = program.module(program.root()) else { return Ok(String::new()) };
	let name = root.key.display_name();
	let source = FormatSource { text: map.text(root.source), comments: &root.parsed.comments };
	let formatted = format(&root.parsed.file, Some(source));
	let mut check_map = SourceMap::new();
	let id = check_map.add(name, formatted.as_str());
	let mut diagnostics = Diagnostics::new();
	let reparsed = parse(id, check_map.text(id), &mut diagnostics);
	if diagnostics.has_errors() || dump_ast(&reparsed.file) != dump_ast(&root.parsed.file) {
		let mut message = render_all(&check_map, &diagnostics);
		let _ = writeln!(
			message,
			"{APP}: error: the formatted text of {name} does not parse to the same AST (formatter bug)"
		);
		return Err(message);
	}
	Ok(formatted)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn args(text: &str) -> Vec<String> {
		text.split_whitespace().map(str::to_owned).collect()
	}

	fn error_of(text: &str) -> String {
		match parse_args(args(text)) {
			Err(message) => message,
			Ok(_) => panic!("`{text}` was accepted"),
		}
	}

	#[test]
	fn parses_options() {
		let Ok(Request::Check(options)) = parse_args(args(
			"a.sinnd -m M -D n=2 --dump graph --dump ast --dump graph -W error -o out.txt b.sinnd",
		)) else {
			panic!("not a check")
		};
		assert_eq!(options.files, ["a.sinnd", "b.sinnd"]);
		assert_eq!(options.model.as_deref(), Some("M"));
		assert_eq!(options.defines, ["n=2"]);
		assert_eq!(options.dumps, [DumpForm::Ast, DumpForm::Graph]);
		assert!(options.warnings_as_errors);
		assert_eq!(options.output.as_deref(), Some("out.txt"));
	}

	#[test]
	fn rejects_invalid_command_lines() {
		assert!(error_of("").contains("no input file"));
		assert!(error_of("a -W all").contains("unknown warning setting `all`"));
		assert!(error_of("a --dump svg").contains("unknown dump form `svg`"));
		assert!(error_of("a --detail full").contains("`--detail` needs `--dump definition`"));
		assert!(error_of("a --dump definition --detail max").contains("unknown detail level"));
		assert!(error_of("a --format --dump ast").contains("exclude each other"));
		assert!(error_of("a -o x").contains("`-o` needs"));
		assert!(error_of("a -D n").contains("needs the form `name=value`"));
		assert!(error_of("a -D 2n=1").contains("is no name"));
		assert!(error_of("a -x").contains("unknown option `-x`"));
	}

	#[test]
	fn renders_syntax_errors_of_define_values() {
		let message = error_of("a -D n=(1");
		assert!(message.starts_with("<-D>:1:"), "{message}");
		assert!(message.contains("invalid value in `-D n=(1`"));
	}
}
