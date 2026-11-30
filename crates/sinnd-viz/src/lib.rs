//! Visualizer app `sinnd-viz`: renders SiNND models as SVG, or as PNG with the feature `png`.
//!
//! The root file is loaded with its imports and checked; then the chart of one definition is drawn
//! (spec §2): the elaborated view of a model (the one `-m` names, else the only model of the file,
//! with `-D` values) or the definition view of a layer or model (`--layer`, symbolic
//! hyper-parameters and all static branches). Each stage runs only if the ones before it found no
//! errors. The elaborated view is rewritten with the `@rewrite` rules of the `--rewrite` files
//! (spec §15.3). The output format comes from `--to` or the extension of `-o`; SVG without `-o` goes to
//! stdout.
//!
//! Options that do not apply to the chosen output or view are command-line warnings (errors with
//! `-W error`). The logic runs over a [`Host`] that reads and writes files, so tests need no
//! processes.

#![forbid(unsafe_code)]

#[cfg(feature = "png")]
pub mod png;

use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::modules::load_program_with;
use sinnd::rewrite::{collect_rules, rewrite};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd::view::definition_view;
use sinnd_cli::defines::{check_define, parse_defines};
use sinnd_cli::files::STDIO;
use sinnd_cli::getopt::{Command, Parser};
use sinnd_cli::usage::{self, ArgSpec, HELP, OptionSpec, VERSION_OPTION};
use sinnd_cli::{ExitCode, IoError, root_path};
use sinnd_render::chart::definition::definition_chart;
use sinnd_render::chart::elaborated::elaborated_chart;
use sinnd_render::chart::{Chart, ChartOptions};
use sinnd_render::{Direction, LayoutOptions, SvgOptions, Theme, render_svg};

pub use sinnd_cli::Host;

/// Name of the app in messages.
pub const APP: &str = "sinnd-viz";

/// Result of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
	pub exit: ExitCode,
	/// Text for stderr: diagnostics, warnings and error messages.
	pub stderr: String,
}

const OUTPUT: OptionSpec = OptionSpec {
	short: Some('o'),
	long: "output",
	arg: ArgSpec::Required("file"),
	help: "write the chart to <file> (`.svg` or `.png`) instead of stdout",
};
const TO: OptionSpec = OptionSpec {
	short: None,
	long: "to",
	arg: ArgSpec::Required("format"),
	help: "output format `svg` or `png`, instead of the extension of -o",
};
const VIEW: OptionSpec = OptionSpec {
	short: None,
	long: "view",
	arg: ArgSpec::Required("view"),
	help: "`elaborated` model (default) or `definition` view of one layer",
};
const LAYER: OptionSpec = OptionSpec {
	short: None,
	long: "layer",
	arg: ArgSpec::Required("name"),
	help: "draw the definition view of the layer or model <name>",
};
const EXPAND: OptionSpec = OptionSpec {
	short: None,
	long: "expand",
	arg: ArgSpec::Required("depth"),
	help: "expand layer calls nested less deeply than <depth> (default 1)",
};
const MODEL: OptionSpec = OptionSpec {
	short: Some('m'),
	long: "model",
	arg: ArgSpec::Required("name"),
	help: "draw the model <name> (needed if the file has several)",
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
const DIRECTION: OptionSpec = OptionSpec {
	short: None,
	long: "direction",
	arg: ArgSpec::Required("dir"),
	help: "flow `down` (default) or `right`",
};
const THEME: OptionSpec = OptionSpec {
	short: None,
	long: "theme",
	arg: ArgSpec::Required("theme"),
	help: "colors `light` (default) or `dark`",
};
const EMBED_FONT: OptionSpec = OptionSpec {
	short: None,
	long: "embed-font",
	arg: ArgSpec::None,
	help: "embed the font in the SVG (about 150 KB)",
};
const SCALE: OptionSpec = OptionSpec {
	short: None,
	long: "scale",
	arg: ArgSpec::Required("factor"),
	help: "pixels per SVG unit of the PNG (default 1)",
};

const REWRITE: OptionSpec = OptionSpec {
	short: None,
	long: "rewrite",
	arg: ArgSpec::Required("file"),
	help: "draw matches of the `@rewrite` layers of <file> as calls (repeatable)",
};

const OPTIONS: [OptionSpec; 15] = [
	HELP,
	VERSION_OPTION,
	OUTPUT,
	TO,
	VIEW,
	LAYER,
	EXPAND,
	MODEL,
	DEFINE,
	WARNINGS,
	DIRECTION,
	THEME,
	EMBED_FONT,
	SCALE,
	REWRITE,
];

const DESCRIPTION: &str =
	"Draws a chart of a SiNND model: the elaborated model (the one -m names, else the only model
of the file) or, with --layer, the definition view of one layer. Writes SVG, or PNG if the
output file ends in `.png`. Diagnostics go to stderr. A file `-` is stdin or stdout.
Exit codes: 0 success, 1 errors in the input, 2 invalid command line, 3 I/O failure.
";

/// Largest PNG in pixels (1 GiB of RGBA); larger charts need a smaller `--scale` or SVG.
pub const MAX_PNG_PIXELS: u64 = 1 << 28;

/// Output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
	Svg,
	Png,
}

impl Format {
	fn from_name(name: &str) -> Option<Format> {
		match name.to_ascii_lowercase().as_str() {
			"svg" => Some(Format::Svg),
			"png" => Some(Format::Png),
			_ => None,
		}
	}
}

/// Which chart to draw (spec §2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum View {
	Elaborated,
	Definition,
}

/// The parsed command line of a run.
#[derive(Debug, Clone)]
struct Options {
	file: String,
	output: Option<String>,
	format: Format,
	view: View,
	layer: Option<String>,
	model: Option<String>,
	/// `-D` arguments as given, `name=value`.
	defines: Vec<String>,
	warnings_as_errors: bool,
	chart: ChartOptions,
	direction: Direction,
	theme: Theme,
	embed_font: bool,
	scale: f64,
	/// The files of `--rewrite`, in command-line order.
	rewrite: Vec<String>,
}

/// What the command line asks for.
enum Request {
	Help,
	Version,
	/// Draw, after printing the command-line warnings.
	Draw(Box<Options>, Vec<String>),
}

/// Runs `sinnd-viz` with the arguments `args` (without the program name).
///
/// @param[in] args - command-line arguments
/// @param[in,out] host - file access
pub fn run(args: Vec<String>, host: &mut dyn Host) -> Outcome {
	let request = match parse_args(args) {
		Ok(request) => request,
		Err(message) => return Outcome { exit: ExitCode::CommandLine, stderr: message },
	};
	let text = match request {
		Request::Help => usage::help_text(APP, &["[options] <file>"], DESCRIPTION, &OPTIONS),
		Request::Version => usage::version_text(APP),
		Request::Draw(options, warnings) => {
			let mut outcome = draw(&options, host);
			outcome.stderr.insert_str(0, &warnings.concat());
			return outcome;
		}
	};
	match host.write(STDIO, text.as_bytes()) {
		Ok(()) => Outcome { exit: ExitCode::Success, stderr: String::new() },
		Err(error) => Outcome { exit: ExitCode::Io, stderr: io_message(&error) },
	}
}

fn command_line_error(message: impl std::fmt::Display) -> String {
	usage::command_line_error(APP, message)
}

/// The options as given, before their combination is checked.
#[derive(Default)]
struct Given {
	files: Vec<String>,
	output: Option<String>,
	to: Option<Format>,
	view: Option<View>,
	layer: Option<String>,
	expand: Option<usize>,
	model: Option<String>,
	defines: Vec<String>,
	warnings_as_errors: bool,
	direction: Direction,
	theme: Theme,
	embed_font: bool,
	scale: Option<f64>,
	rewrite: Vec<String>,
}

fn parse_args(args: Vec<String>) -> Result<Request, String> {
	let mut given = Given::default();
	let mut parser = Parser::new(usage::configs(&OPTIONS), args.into_iter());
	loop {
		let command = parser.next_opt().map_err(command_line_error)?;
		let (config, value) = match command {
			Command::Opt(config, value) => (config, value.unwrap_or_default()),
			Command::Rest(rest) => {
				given.files = rest;
				break;
			}
		};
		if HELP.matches(config) {
			return Ok(Request::Help);
		} else if VERSION_OPTION.matches(config) {
			return Ok(Request::Version);
		} else if OUTPUT.matches(config) {
			given.output = Some(value);
		} else if TO.matches(config) {
			let Some(format) = Format::from_name(&value) else {
				return Err(command_line_error(format!(
					"unknown output format `{value}`; expected `svg` or `png`"
				)));
			};
			given.to = Some(format);
		} else if VIEW.matches(config) {
			given.view = Some(match value.as_str() {
				"elaborated" => View::Elaborated,
				"definition" => View::Definition,
				_ => {
					return Err(command_line_error(format!(
						"unknown view `{value}`; expected `elaborated` or `definition`"
					)));
				}
			});
		} else if LAYER.matches(config) {
			given.layer = Some(value);
		} else if EXPAND.matches(config) {
			let Ok(depth) = value.parse::<usize>() else {
				return Err(command_line_error(format!(
					"invalid expansion depth `{value}`; expected a number of levels"
				)));
			};
			given.expand = Some(depth);
		} else if MODEL.matches(config) {
			given.model = Some(value);
		} else if DEFINE.matches(config) {
			check_define(APP, &value)?;
			given.defines.push(value);
		} else if WARNINGS.matches(config) {
			if value != "error" {
				return Err(command_line_error(format!(
					"unknown warning setting `{value}`; only `-W error` is supported"
				)));
			}
			given.warnings_as_errors = true;
		} else if DIRECTION.matches(config) {
			given.direction = match value.as_str() {
				"down" => Direction::TopBottom,
				"right" => Direction::LeftRight,
				_ => {
					return Err(command_line_error(format!(
						"unknown direction `{value}`; expected `down` or `right`"
					)));
				}
			};
		} else if THEME.matches(config) {
			given.theme = match value.as_str() {
				"light" => Theme::LIGHT,
				"dark" => Theme::DARK,
				_ => {
					return Err(command_line_error(format!(
						"unknown theme `{value}`; expected `light` or `dark`"
					)));
				}
			};
		} else if EMBED_FONT.matches(config) {
			given.embed_font = true;
		} else if REWRITE.matches(config) {
			given.rewrite.push(value);
		} else if SCALE.matches(config) {
			match value.parse::<f64>() {
				Ok(scale) if scale.is_finite() && scale > 0.0 => given.scale = Some(scale),
				_ => {
					return Err(command_line_error(format!(
						"invalid scale `{value}`; expected a positive number"
					)));
				}
			}
		}
	}
	combine(given)
}

/// Checks the combination of the given options and derives format and view.
fn combine(given: Given) -> Result<Request, String> {
	let file = match given.files.as_slice() {
		[] => return Err(command_line_error("no input file")),
		[file] => file.clone(),
		[_, extra, ..] => {
			return Err(command_line_error(format!(
				"unexpected argument `{extra}`; sinnd-viz draws one file"
			)));
		}
	};
	let format = match (given.to, given.output.as_deref()) {
		(Some(format), _) => format,
		(None, None) | (None, Some(STDIO)) => Format::Svg,
		(None, Some(output)) => format_of_extension(output)?,
	};
	if format == Format::Png {
		if !cfg!(feature = "png") {
			return Err(command_line_error(
				"PNG output is not available; this sinnd-viz was built without the feature `png`",
			));
		}
		if given.output.is_none() {
			return Err(command_line_error("PNG output needs `-o <file>` (`-o -` for stdout)"));
		}
	}
	let view = match (given.view, &given.layer) {
		(Some(View::Elaborated), Some(_)) => {
			return Err(command_line_error("`--layer` needs the definition view"));
		}
		(Some(view), _) => view,
		(None, Some(_)) => View::Definition,
		(None, None) => View::Elaborated,
	};
	let mut warnings = Vec::new();
	let mut warn = |message: &str| {
		warnings.push(message.to_owned());
	};
	if format == Format::Svg && given.scale.is_some() {
		warn("`--scale` only applies to PNG output");
	}
	if format == Format::Png && given.embed_font {
		warn("`--embed-font` only applies to SVG output");
	}
	if view == View::Definition {
		if given.expand.is_some() {
			warn("`--expand` only applies to the elaborated view");
		}
		if !given.defines.is_empty() {
			warn("`-D` only applies to the elaborated view");
		}
		if !given.rewrite.is_empty() {
			warn("`--rewrite` only applies to the elaborated view");
		}
		if given.layer.is_some() && given.model.is_some() {
			warn("`-m` has no effect with `--layer`");
		}
	}
	if given.warnings_as_errors && !warnings.is_empty() {
		return Err(command_line_error(format!("{} (`-W error`)", warnings[0])));
	}
	let warnings =
		warnings.iter().map(|message| format!("{APP}: warning: {message}; ignored\n")).collect();
	let options = Options {
		file,
		output: given.output,
		format,
		view,
		layer: given.layer,
		model: given.model,
		defines: given.defines,
		warnings_as_errors: given.warnings_as_errors,
		chart: ChartOptions { expand: given.expand.unwrap_or(ChartOptions::default().expand) },
		direction: given.direction,
		theme: given.theme,
		embed_font: given.embed_font,
		scale: given.scale.unwrap_or(1.0),
		rewrite: match view {
			View::Elaborated => given.rewrite,
			View::Definition => Vec::new(),
		},
	};
	Ok(Request::Draw(Box::new(options), warnings))
}

/// Returns the format of an output file from its extension.
fn format_of_extension(output: &str) -> Result<Format, String> {
	let extension = std::path::Path::new(output).extension().and_then(|e| e.to_str());
	extension.and_then(Format::from_name).ok_or_else(|| {
		command_line_error(format!(
			"cannot tell the format of `{output}`; name it `.svg` or `.png`, or give `--to`"
		))
	})
}

fn io_message(error: &IoError) -> String {
	format!("{APP}: error: {error}\n")
}

fn draw(options: &Options, host: &mut dyn Host) -> Outcome {
	let failure = |exit, stderr| Outcome { exit, stderr };
	let content = match host.read(&options.file) {
		Ok(content) => content,
		Err(error) => return failure(ExitCode::Io, io_message(&error)),
	};
	let mut rule_files = Vec::with_capacity(options.rewrite.len());
	for path in &options.rewrite {
		match host.read(path) {
			Ok(content) => rule_files.push((root_path(path), content)),
			Err(error) => return failure(ExitCode::Io, io_message(&error)),
		}
	}
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	diagnostics.set_warnings_as_errors(options.warnings_as_errors);
	let chart = build_chart(options, content, rule_files, host, &mut map, &mut diagnostics);
	let mut stderr = render_all(&map, &diagnostics);
	let Some(chart) = chart.filter(|_| !diagnostics.has_errors()) else {
		return failure(ExitCode::InputErrors, stderr);
	};
	let svg = render_svg(
		&chart,
		&LayoutOptions { direction: options.direction },
		&SvgOptions {
			theme: options.theme,
			embed_font: options.embed_font,
			..SvgOptions::default()
		},
	);
	let data = match options.format {
		Format::Svg => svg.into_bytes(),
		Format::Png => match to_png(&svg, options.scale) {
			Ok(data) => data,
			Err(message) => {
				stderr.push_str(&format!("{APP}: error: {message}\n"));
				return failure(ExitCode::InputErrors, stderr);
			}
		},
	};
	let target = options.output.as_deref().unwrap_or(STDIO);
	if let Err(error) = host.write(target, &data) {
		stderr.push_str(&io_message(&error));
		return failure(ExitCode::Io, stderr);
	}
	Outcome { exit: ExitCode::Success, stderr }
}

#[cfg(feature = "png")]
fn to_png(svg: &str, scale: f64) -> Result<Vec<u8>, String> {
	png::svg_to_png(svg, scale, MAX_PNG_PIXELS).map_err(|error| error.to_string())
}

/// Without the feature `png`, the command line never selects PNG output.
#[cfg(not(feature = "png"))]
fn to_png(_svg: &str, _scale: f64) -> Result<Vec<u8>, String> {
	Err("PNG output is not available".to_owned())
}

/// Loads and checks the root file with the rule files `rule_files` (path and content) and builds
/// the chart of the selected definition.
fn build_chart(
	options: &Options,
	content: Vec<u8>,
	rule_files: Vec<(String, Vec<u8>)>,
	host: &mut dyn Host,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<Chart> {
	let root = root_path(&options.file);
	let (program, rule_modules) =
		load_program_with(&root, content, rule_files, host.loader(), map, diagnostics);
	// syntax and import errors would give follow-up errors in the later stages
	if diagnostics.has_errors() {
		return None;
	}
	let semantics = check_program(&program, diagnostics);
	if diagnostics.has_errors() {
		return None;
	}
	check_shapes(&program, &semantics, diagnostics);
	if diagnostics.has_errors() {
		return None;
	}
	let rules = collect_rules(&program, &rule_modules, diagnostics);
	if diagnostics.has_errors() {
		return None;
	}
	match options.view {
		View::Elaborated => {
			let overrides = parse_defines(&options.defines, map, diagnostics);
			let model = program.select_model(options.model.as_deref(), diagnostics)?;
			let mut graph = elaborate(&program, &semantics, model, &overrides, diagnostics)?;
			rewrite(&program, &semantics, &rules, &mut graph);
			Some(elaborated_chart(&graph, &program, &options.chart))
		}
		View::Definition => {
			let id = match &options.layer {
				Some(layer) => program.select_definition(layer, diagnostics)?,
				None => program.select_model(options.model.as_deref(), diagnostics)?,
			};
			let view = definition_view(&program, &semantics, id)?;
			Some(definition_chart(&program, &view))
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn args(text: &str) -> Vec<String> {
		text.split_whitespace().map(str::to_owned).collect()
	}

	fn options_of(text: &str) -> (Options, Vec<String>) {
		match parse_args(args(text)) {
			Ok(Request::Draw(options, warnings)) => (*options, warnings),
			Ok(_) => panic!("`{text}` is no drawing"),
			Err(message) => panic!("`{text}` was rejected: {message}"),
		}
	}

	fn error_of(text: &str) -> String {
		match parse_args(args(text)) {
			Err(message) => message,
			Ok(_) => panic!("`{text}` was accepted"),
		}
	}

	#[test]
	fn defaults() {
		let (options, warnings) = options_of("a.sinnd");
		assert_eq!(options.file, "a.sinnd");
		assert_eq!(options.format, Format::Svg);
		assert_eq!(options.view, View::Elaborated);
		assert_eq!(options.chart.expand, 1);
		assert_eq!(options.direction, Direction::TopBottom);
		assert_eq!(options.theme, Theme::LIGHT);
		assert!(!options.embed_font);
		assert!(warnings.is_empty());
	}

	#[test]
	fn parses_options() {
		let (options, warnings) = options_of(
			"a.sinnd -o out.SVG -m M -D n=2 --expand 3 --direction right --theme dark --embed-font",
		);
		assert_eq!(options.output.as_deref(), Some("out.SVG"));
		assert_eq!(options.format, Format::Svg);
		assert_eq!(options.model.as_deref(), Some("M"));
		assert_eq!(options.defines, ["n=2"]);
		assert_eq!(options.chart.expand, 3);
		assert_eq!(options.direction, Direction::LeftRight);
		assert_eq!(options.theme, Theme::DARK);
		assert!(options.embed_font);
		assert!(warnings.is_empty());
	}

	#[test]
	fn layer_implies_the_definition_view_2() {
		let (options, _) = options_of("a.sinnd --layer Block");
		assert_eq!(options.view, View::Definition);
		assert_eq!(options.layer.as_deref(), Some("Block"));
		let (options, _) = options_of("a.sinnd --view definition");
		assert_eq!(options.view, View::Definition);
		assert_eq!(options.layer, None);
		assert!(error_of("a --view elaborated --layer B").contains("needs the definition view"));
	}

	#[test]
	fn format_from_to_or_extension() {
		assert_eq!(options_of("a -o x.txt --to svg").0.format, Format::Svg);
		assert_eq!(options_of("a -o -").0.format, Format::Svg);
		assert!(error_of("a -o x.txt").contains("cannot tell the format of `x.txt`"));
		assert!(error_of("a -o x").contains("cannot tell the format"));
		assert!(error_of("a --to gif").contains("unknown output format `gif`"));
	}

	#[cfg(feature = "png")]
	#[test]
	fn png_needs_an_output_file() {
		let (options, _) = options_of("a -o x.Png --scale 2.5");
		assert_eq!(options.format, Format::Png);
		assert_eq!(options.scale, 2.5);
		assert_eq!(options_of("a -o - --to png").0.format, Format::Png);
		assert!(error_of("a --to png").contains("PNG output needs `-o <file>`"));
	}

	#[cfg(not(feature = "png"))]
	#[test]
	fn png_is_unavailable_without_the_feature() {
		assert!(error_of("a -o x.png").contains("without the feature `png`"));
	}

	#[test]
	fn warns_about_options_without_effect() {
		let (_, warnings) = options_of("a --scale 2 --layer L -m M --expand 2 -D n=1");
		assert_eq!(
			warnings,
			[
				"sinnd-viz: warning: `--scale` only applies to PNG output; ignored\n",
				"sinnd-viz: warning: `--expand` only applies to the elaborated view; ignored\n",
				"sinnd-viz: warning: `-D` only applies to the elaborated view; ignored\n",
				"sinnd-viz: warning: `-m` has no effect with `--layer`; ignored\n",
			]
		);
		assert!(
			error_of("a --scale 2 -W error")
				.contains("error: `--scale` only applies to PNG output (`-W error`)")
		);
	}

	#[test]
	fn rejects_invalid_command_lines() {
		assert!(error_of("").contains("no input file"));
		assert!(error_of("a b").contains("unexpected argument `b`"));
		assert!(error_of("a --view full").contains("unknown view `full`"));
		assert!(error_of("a --expand -1").contains("invalid expansion depth `-1`"));
		assert!(error_of("a --direction up").contains("unknown direction `up`"));
		assert!(error_of("a --theme blue").contains("unknown theme `blue`"));
		assert!(error_of("a --scale 0").contains("invalid scale `0`"));
		assert!(error_of("a --scale inf").contains("invalid scale `inf`"));
		assert!(error_of("a --scale NaN").contains("invalid scale `NaN`"));
		assert!(error_of("a -W all").contains("unknown warning setting `all`"));
		assert!(error_of("a -D n").contains("needs the form `name=value`"));
		assert!(error_of("a -x").contains("unknown option `-x`"));
	}
}
