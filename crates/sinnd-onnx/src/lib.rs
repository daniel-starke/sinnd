//! Converter app `sinnd-onnx`: exports SiNND models to ONNX and imports ONNX models as SiNND.
//! [`protobuf`] is the own wire-format codec, [`onnx`] the ONNX message types over it, [`export`]
//! the SiNND → ONNX export (interop §2–§4), [`import`] the ONNX → SiNND import (interop §5),
//! [`checkpoint`] the checkpoint files of `--weights <file>` (interop §3.4), [`external`] the
//! external data files of large models (interop §3.4), [`compare`] the structural equality of the
//! round trip (interop §5.4).
//!
//! The direction comes from the extension of the input: `.sinnd` exports the model `-m` names
//! (else the only model of the file) with the `-D` values, `.onnx` imports. The root file is
//! loaded with its imports, checked and elaborated; each stage runs only if the ones before it
//! found no errors. The ONNX model is binary, so it needs `-o` (`-o -` for stdout). An import
//! writes SiNND text to `-o`, else to stdout, after the text passed the checks and elaborated
//! (interop §5.4). `--external-data <file>` writes the large initializers of an export to `<file>`
//! in the directory of `-o`; external data of ONNX inputs and checkpoints is read relative to
//! their directory.
//!
//! The logic runs over a [`Host`] that reads and writes files, so tests need no processes.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod compare;
pub mod export;
pub mod external;
pub mod import;
pub mod onnx;
pub mod protobuf;

use checkpoint::CheckpointFormat;
use export::{
	DimNames, ExportOptions, MAX_OPSET, MIN_OPSET, Weights, dtype_from_name, is_real_type,
};
use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::modules::load_program;
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd_cli::defines::{check_define, parse_defines};
use sinnd_cli::getopt::{Command, Parser};
use sinnd_cli::usage::{self, ArgSpec, HELP, OptionSpec, VERSION_OPTION};
use sinnd_cli::{ExitCode, IoError, root_path};

pub use sinnd_cli::Host;

/// Name of the app in messages.
pub const APP: &str = "sinnd-onnx";

/// Result of a run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
	pub exit: ExitCode,
	/// Text for stderr: diagnostics and error messages.
	pub stderr: String,
}

const OUTPUT: OptionSpec = OptionSpec {
	short: Some('o'),
	long: "output",
	arg: ArgSpec::Required("file"),
	help: "write the result to <file> (`-` for stdout)",
};
const MODEL: OptionSpec = OptionSpec {
	short: Some('m'),
	long: "model",
	arg: ArgSpec::Required("name"),
	help: "export the model <name> (needed if the file has several)",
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
const OPSET: OptionSpec = OptionSpec {
	short: None,
	long: "opset",
	arg: ArgSpec::Required("n"),
	help: "opset of the default domain, 18 to 23 (default 23)",
};
const WEIGHTS: OptionSpec = OptionSpec {
	short: None,
	long: "weights",
	arg: ArgSpec::Required("mode"),
	help: "parameters as graph `inputs` (default), `zeros` or `random` initializers, or initializers from a checkpoint `<file>.safetensors` or `<file>.onnx`",
};
const SEED: OptionSpec = OptionSpec {
	short: None,
	long: "seed",
	arg: ArgSpec::Required("n"),
	help: "seed of `--weights random` (default 0)",
};
const DTYPE: OptionSpec = OptionSpec {
	short: None,
	long: "dtype",
	arg: ArgSpec::Required("input=type"),
	help: "element type of a model input, e.g. `tokens=int64` (repeatable)",
};
const REAL_TYPE: OptionSpec = OptionSpec {
	short: None,
	long: "real-type",
	arg: ArgSpec::Required("type"),
	help: "element type of parameters and floats: `float` (default), `float16`, `bfloat16`, `double`",
};
const FUNCTIONS: OptionSpec = OptionSpec {
	short: None,
	long: "functions",
	arg: ArgSpec::None,
	help: "export layers as model-local functions instead of inlining them",
};
const NO_CUSTOM_OPS: OptionSpec = OptionSpec {
	short: None,
	long: "no-custom-ops",
	arg: ArgSpec::None,
	help: "report ops without ONNX mapping as errors instead of exporting custom ops",
};
const DROP_DROPOUT: OptionSpec = OptionSpec {
	short: None,
	long: "drop-dropout",
	arg: ArgSpec::None,
	help: "leave `Dropout` out of the model",
};
const EXTERNAL_DATA: OptionSpec = OptionSpec {
	short: None,
	long: "external-data",
	arg: ArgSpec::Required("file"),
	help: "write initializers of at least 1 KiB to <file>, relative to the directory of `-o`",
};
const DIM_NAMES: OptionSpec = OptionSpec {
	short: None,
	long: "dim-names",
	arg: ArgSpec::Required("mode"),
	help: "dims of symbolic expressions `unnamed` (default) or `generated` (`H_div_2`)",
};

const RAISE: OptionSpec = OptionSpec {
	short: None,
	long: "raise",
	arg: ArgSpec::None,
	help: "import: raise subgraphs that equal std decompositions to their ops",
};

const OPTIONS: [OptionSpec; 17] = [
	HELP,
	VERSION_OPTION,
	OUTPUT,
	MODEL,
	DEFINE,
	WARNINGS,
	OPSET,
	WEIGHTS,
	SEED,
	DTYPE,
	REAL_TYPE,
	FUNCTIONS,
	NO_CUSTOM_OPS,
	DROP_DROPOUT,
	DIM_NAMES,
	EXTERNAL_DATA,
	RAISE,
];

const DESCRIPTION: &str =
	"Converts between SiNND and ONNX: a `.sinnd` input exports its model (the one -m names, else
the only model of the file) to ONNX, a `.onnx` input is imported as SiNND text (to -o, else to
stdout). Export options have no effect on imports, `--raise` none on exports. Diagnostics go to
stderr.
A file `-` is stdin or stdout. Exit codes: 0 success, 1 errors in the input, 2 invalid command
line, 3 I/O failure.
";

/// The parsed command line of an export.
#[derive(Debug, Clone)]
struct Options {
	input: String,
	output: String,
	model: Option<String>,
	/// `-D` arguments as given, `name=value`.
	defines: Vec<String>,
	warnings_as_errors: bool,
	export: ExportOptions,
	/// The checkpoint file of `--weights <file>`.
	checkpoint: Option<String>,
}

/// The parsed command line of an import.
#[derive(Debug, Clone)]
struct ImportRequest {
	input: String,
	output: String,
	warnings_as_errors: bool,
	options: import::ImportOptions,
}

/// What the command line asks for.
enum Request {
	Help,
	Version,
	Export(Box<Options>),
	Import(Box<ImportRequest>),
}

/// Runs `sinnd-onnx` with the arguments `args` (without the program name).
///
/// @param[in] args - command-line arguments
/// @param[in,out] host - file access
pub fn run(args: Vec<String>, host: &mut dyn Host) -> Outcome {
	let (request, warnings) = match parse_args(args) {
		Ok(parsed) => parsed,
		Err(message) => return Outcome { exit: ExitCode::CommandLine, stderr: message },
	};
	let warnings: String = warnings
		.iter()
		.map(|message| {
			format!(
				"{APP}: warning: {message}; ignored
"
			)
		})
		.collect();
	let text = match request {
		Request::Help => usage::help_text(
			APP,
			&["[options] <in.sinnd> -o <out.onnx>", "[options] <in.onnx> [-o <out.sinnd>]"],
			DESCRIPTION,
			&OPTIONS,
		),
		Request::Version => usage::version_text(APP),
		Request::Export(options) => return with_warnings(warnings, export_file(&options, host)),
		Request::Import(request) => return with_warnings(warnings, import_file(&request, host)),
	};
	match host.write(sinnd_cli::files::STDIO, text.as_bytes()) {
		Ok(()) => Outcome { exit: ExitCode::Success, stderr: String::new() },
		Err(error) => Outcome { exit: ExitCode::Io, stderr: io_message(&error) },
	}
}

fn with_warnings(warnings: String, mut outcome: Outcome) -> Outcome {
	outcome.stderr.insert_str(0, &warnings);
	outcome
}

fn command_line_error(message: impl std::fmt::Display) -> String {
	usage::command_line_error(APP, message)
}

fn io_message(error: &IoError) -> String {
	format!("{APP}: error: {error}\n")
}

/// Parses the command line; returns the request and the command-line warnings.
fn parse_args(args: Vec<String>) -> Result<(Request, Vec<String>), String> {
	let files: Vec<String>;
	let mut output = None;
	let mut model = None;
	let mut defines = Vec::new();
	let mut warnings_as_errors = false;
	let mut export = ExportOptions::default();
	let mut checkpoint = None;
	let mut raise = false;
	// options of one direction given for the other (command-line warnings)
	let mut export_only: Vec<String> = Vec::new();
	let mut parser = Parser::new(usage::configs(&OPTIONS), args.into_iter());
	loop {
		let command = parser.next_opt().map_err(command_line_error)?;
		let (config, value) = match command {
			Command::Opt(config, value) => (config, value.unwrap_or_default()),
			Command::Rest(rest) => {
				files = rest;
				break;
			}
		};
		let export_option = [MODEL, DEFINE, OPSET, WEIGHTS, SEED, DTYPE, REAL_TYPE]
			.iter()
			.chain(&[FUNCTIONS, NO_CUSTOM_OPS, DROP_DROPOUT, DIM_NAMES, EXTERNAL_DATA])
			.find(|option| option.matches(config));
		if let Some(option) = export_option {
			let spelled = match option.short {
				Some(short) if option.long.is_empty() => format!("-{short}"),
				_ => format!("--{}", option.long),
			};
			if !export_only.contains(&spelled) {
				export_only.push(spelled);
			}
		}
		if HELP.matches(config) {
			return Ok((Request::Help, Vec::new()));
		} else if VERSION_OPTION.matches(config) {
			return Ok((Request::Version, Vec::new()));
		} else if OUTPUT.matches(config) {
			output = Some(value);
		} else if MODEL.matches(config) {
			model = Some(value);
		} else if DEFINE.matches(config) {
			check_define(APP, &value)?;
			defines.push(value);
		} else if WARNINGS.matches(config) {
			if value != "error" {
				return Err(command_line_error(format!(
					"unknown warning setting `{value}`; only `-W error` is supported"
				)));
			}
			warnings_as_errors = true;
		} else if OPSET.matches(config) {
			match value.parse::<i64>() {
				Ok(opset) if (MIN_OPSET..=MAX_OPSET).contains(&opset) => export.opset = opset,
				_ => {
					return Err(command_line_error(format!(
						"invalid opset `{value}`; expected {MIN_OPSET} to {MAX_OPSET}"
					)));
				}
			}
		} else if WEIGHTS.matches(config) {
			checkpoint = None;
			export.weights = match value.as_str() {
				"inputs" => Weights::Inputs,
				"zeros" => Weights::Zeros,
				"random" => Weights::Random,
				_ if CheckpointFormat::of_path(&value).is_some() => {
					checkpoint = Some(value);
					Weights::Zeros
				}
				_ => {
					return Err(command_line_error(format!(
						"unknown weights mode `{value}`; expected `inputs`, `zeros`, `random` or a checkpoint file `.safetensors` or `.onnx`"
					)));
				}
			};
		} else if SEED.matches(config) {
			let Ok(seed) = value.parse::<u64>() else {
				return Err(command_line_error(format!(
					"invalid seed `{value}`; expected a number"
				)));
			};
			export.seed = seed;
		} else if DTYPE.matches(config) {
			let Some((input, name)) = value.split_once('=') else {
				return Err(command_line_error(format!(
					"`--dtype {value}` needs the form `input=type`"
				)));
			};
			let Some(dtype) = dtype_from_name(name) else {
				return Err(command_line_error(format!(
					"unknown element type `{name}` in `--dtype {value}`"
				)));
			};
			export.dtypes.retain(|(known, _)| known != input);
			export.dtypes.push((input.to_owned(), dtype));
		} else if REAL_TYPE.matches(config) {
			match dtype_from_name(&value).filter(|&dtype| is_real_type(dtype)) {
				Some(dtype) => export.real_type = dtype,
				None => {
					return Err(command_line_error(format!(
						"invalid real type `{value}`; expected `float`, `float16`, `bfloat16` or `double`"
					)));
				}
			}
		} else if FUNCTIONS.matches(config) {
			export.functions = true;
		} else if NO_CUSTOM_OPS.matches(config) {
			export.custom_ops = false;
		} else if DROP_DROPOUT.matches(config) {
			export.drop_dropout = true;
		} else if EXTERNAL_DATA.matches(config) {
			external::check_location(&value).map_err(command_line_error)?;
			export.external_data = Some(value);
		} else if RAISE.matches(config) {
			raise = true;
		} else if DIM_NAMES.matches(config) {
			export.dim_names = match value.as_str() {
				"unnamed" => DimNames::Unnamed,
				"generated" => DimNames::Generated,
				_ => {
					return Err(command_line_error(format!(
						"unknown dim names `{value}`; expected `unnamed` or `generated`"
					)));
				}
			};
		}
	}
	let input = match files.as_slice() {
		[] => return Err(command_line_error("no input file")),
		[file] => file.clone(),
		[_, extra, ..] => {
			return Err(command_line_error(format!(
				"unexpected argument `{extra}`; sinnd-onnx converts one file"
			)));
		}
	};
	let extension = std::path::Path::new(&input).extension().and_then(|e| e.to_str());
	let mut warnings = Vec::new();
	match extension.map(str::to_ascii_lowercase).as_deref() {
		Some("sinnd") => {
			if raise {
				warnings.push("`--raise` only applies to imports".to_owned());
			}
		}
		Some("onnx") => {
			for option in &export_only {
				warnings.push(format!("`{option}` only applies to exports"));
			}
			if let Some(first) = warnings.first().filter(|_| warnings_as_errors) {
				return Err(command_line_error(format!("{first} (`-W error`)")));
			}
			let request = ImportRequest {
				input,
				output: output.unwrap_or_else(|| sinnd_cli::files::STDIO.to_owned()),
				warnings_as_errors,
				options: import::ImportOptions { raise },
			};
			return Ok((Request::Import(Box::new(request)), warnings));
		}
		_ => {
			return Err(command_line_error(format!(
				"cannot tell the direction of `{input}`; name it `.sinnd` to export or `.onnx` to import"
			)));
		}
	}
	if let Some(first) = warnings.first().filter(|_| warnings_as_errors) {
		return Err(command_line_error(format!("{first} (`-W error`)")));
	}
	let Some(output) = output else {
		return Err(command_line_error("the ONNX model needs `-o <file>` (`-o -` for stdout)"));
	};
	if export.external_data.is_some() && output == sinnd_cli::files::STDIO {
		return Err(command_line_error(
			"`--external-data` needs `-o <file>`: the data file is placed next to the model",
		));
	}
	let options = Options { input, output, model, defines, warnings_as_errors, export, checkpoint };
	Ok((Request::Export(Box::new(options)), warnings))
}

fn export_file(options: &Options, host: &mut dyn Host) -> Outcome {
	let failure = |exit, stderr| Outcome { exit, stderr };
	let content = match host.read(&options.input) {
		Ok(content) => content,
		Err(error) => return failure(ExitCode::Io, io_message(&error)),
	};
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	diagnostics.set_warnings_as_errors(options.warnings_as_errors);
	let mut export = options.export.clone();
	if let Some(path) = &options.checkpoint {
		let bytes = match host.read(path) {
			Ok(bytes) => bytes,
			Err(error) => return failure(ExitCode::Io, io_message(&error)),
		};
		let mut read = |path: &str, offset, length| {
			host.read_range(path, offset, length).map_err(|error| error.to_string())
		};
		match load_checkpoint_with(path, &bytes, &mut read, &mut map, &mut diagnostics) {
			Some(checkpoint) => export.weights = Weights::Checkpoint(std::rc::Rc::new(checkpoint)),
			None => return failure(ExitCode::InputErrors, render_all(&map, &diagnostics)),
		}
	}
	let model = export_model(options, &export, content, host, &mut map, &mut diagnostics);
	let mut stderr = render_all(&map, &diagnostics);
	let Some(model) = model.filter(|_| !diagnostics.has_errors()) else {
		return failure(ExitCode::InputErrors, stderr);
	};
	if let (Some(location), Some(data)) = (&export.external_data, &model.external_data) {
		// checked on the command line, so the path exists
		let path = external::data_path(&options.output, location).unwrap_or_default();
		if let Err(error) = host.write(&path, data) {
			stderr.push_str(&io_message(&error));
			return failure(ExitCode::Io, stderr);
		}
	}
	let data = onnx::encode_model(&model.model);
	if let Err(error) = host.write(&options.output, &data) {
		stderr.push_str(&io_message(&error));
		return failure(ExitCode::Io, stderr);
	}
	Outcome { exit: ExitCode::Success, stderr }
}

fn import_file(request: &ImportRequest, host: &mut dyn Host) -> Outcome {
	let failure = |exit, stderr| Outcome { exit, stderr };
	let content = match host.read(&request.input) {
		Ok(content) => content,
		Err(error) => return failure(ExitCode::Io, io_message(&error)),
	};
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	diagnostics.set_warnings_as_errors(request.warnings_as_errors);
	let mut read = |path: &str, offset, length| {
		host.read_range(path, offset, length).map_err(|error| error.to_string())
	};
	let text = import_model_with(
		&request.input,
		&content,
		&mut read,
		&request.options,
		&mut map,
		&mut diagnostics,
	);
	let mut stderr = render_all(&map, &diagnostics);
	let Some(text) = text.filter(|_| !diagnostics.has_errors()) else {
		return failure(ExitCode::InputErrors, stderr);
	};
	if let Err(error) = host.write(&request.output, text.as_bytes()) {
		stderr.push_str(&io_message(&error));
		return failure(ExitCode::Io, stderr);
	}
	Outcome { exit: ExitCode::Success, stderr }
}

/// Decodes and imports an ONNX model and checks the SiNND text through the pipeline
/// (interop §5.4); returns the text. External data cannot be read.
///
/// @param[in] input - name of the input file for messages
/// @param[in] content - the ONNX model
/// @param[in] options - the import configuration
/// @param[in,out] map - receives the sources
/// @param[in,out] diagnostics - receives errors and warnings
pub fn import_model(
	input: &str,
	content: &[u8],
	options: &import::ImportOptions,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<String> {
	import_model_with(input, content, &mut external::no_files, options, map, diagnostics)
}

/// [`import_model`] that reads the external data of the tensors the importer may read (at most
/// [`import::MAX_READ_VALUES`] values) with `read`, relative to the directory of `input`
/// (interop §5.1). Unreadable external data is a warning; the tensor is imported without values.
///
/// @param[in] input - path of the input file, for messages and external data
/// @param[in] content - the ONNX model
/// @param[in,out] read - reads a byte range of an external data file
/// @param[in] options - the import configuration
/// @param[in,out] map - receives the sources
/// @param[in,out] diagnostics - receives errors and warnings
pub fn import_model_with(
	input: &str,
	content: &[u8],
	read: &mut external::ReadRange,
	options: &import::ImportOptions,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<String> {
	let mut model = match onnx::decode_model(content) {
		Ok(model) => model,
		Err(error) => {
			let source = map.add(input, "");
			diagnostics.push(sinnd::diag::Diagnostic::new(
				sinnd::diag::Code::InvalidOnnx,
				sinnd::source::Span::at(source, 0),
				format!("the ONNX model cannot be read: {error}"),
			));
			return None;
		}
	};
	let mut unreadable = Vec::new();
	external::for_each_external(&mut model, &mut |tensor| {
		let count = import::element_count(&tensor.dims);
		if count.is_none_or(|count| count > import::MAX_READ_VALUES) {
			return;
		}
		match external::load(tensor, input, read) {
			Ok(data) => external::inline(tensor, data),
			Err(reason) => unreadable.push((tensor.name.clone(), reason)),
		}
	});
	if !unreadable.is_empty() {
		let source = map.add(input, "");
		for (name, reason) in unreadable {
			diagnostics.push(sinnd::diag::Diagnostic::new(
				sinnd::diag::Code::ExternalDataUnreadable,
				sinnd::source::Span::at(source, 0),
				format!(
					"the external data of `{name}` cannot be read: {reason}; imported without values"
				),
			));
		}
	}
	let text = import::import(&model, input, options, map, diagnostics)?;
	let name = imported_name(input);
	validate_import(&name, &text, map, diagnostics).then_some(text)
}

/// The name of the SiNND text of an import for messages: the input with `.sinnd` extension.
fn imported_name(input: &str) -> String {
	let path = std::path::Path::new(input);
	match path.file_stem().and_then(|stem| stem.to_str()) {
		Some(stem) if input != sinnd_cli::files::STDIO => format!("{stem}.sinnd"),
		_ => "<imported>.sinnd".to_owned(),
	}
}

/// Runs imported SiNND text through the pipeline (interop §5.4): it must parse, check and
/// elaborate without errors. Problems are reported in the text, followed by an error that the
/// import is invalid; returns `true` if it passed.
///
/// @param[in] name - file name of the text for messages
/// @param[in] text - the imported SiNND text
/// @param[in,out] map - receives the sources
/// @param[in,out] diagnostics - receives errors and warnings
pub fn validate_import(
	name: &str,
	text: &str,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> bool {
	let mut found = Diagnostics::new();
	let mut loader = sinnd::modules::MemoryLoader::new();
	let program = load_program(name, text.as_bytes().to_vec(), &mut loader, map, &mut found);
	if !found.has_errors() {
		let semantics = check_program(&program, &mut found);
		if !found.has_errors() {
			check_shapes(&program, &semantics, &mut found);
		}
		if !found.has_errors()
			&& let Some(model) = program.select_model(None, &mut found)
		{
			elaborate(&program, &semantics, model, &[], &mut found);
		}
	}
	let failed = found.has_errors();
	// the checks of the text found what the importer got wrong; warnings of the text are kept
	for diagnostic in found.items() {
		diagnostics.push(diagnostic.clone());
	}
	if failed {
		let source = map.add(name, "");
		diagnostics.push(sinnd::diag::Diagnostic::new(
			sinnd::diag::Code::ImportInvalid,
			sinnd::source::Span::at(source, 0),
			"the imported SiNND model does not pass the checks; this is a bug of the importer",
		));
	}
	!failed
}

/// Reads a checkpoint file of `--weights <file>` (interop §3.4); problems are reported as error
/// of the file.
///
/// @param[in] path - the file name; its extension gives the format
/// @param[in] bytes - the content of the file
/// @param[in,out] map - receives the file name as source
/// @param[in,out] diagnostics - receives the error
pub fn load_checkpoint(
	path: &str,
	bytes: &[u8],
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<checkpoint::Checkpoint> {
	load_checkpoint_with(path, bytes, &mut external::no_files, map, diagnostics)
}

/// [`load_checkpoint`] that reads the external data of an ONNX checkpoint with `read`, relative
/// to the directory of `path`.
///
/// @param[in] path - the file name; its extension gives the format
/// @param[in] bytes - the content of the file
/// @param[in,out] read - reads a byte range of an external data file
/// @param[in,out] map - receives the file name as source
/// @param[in,out] diagnostics - receives the error
pub fn load_checkpoint_with(
	path: &str,
	bytes: &[u8],
	read: &mut external::ReadRange,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<checkpoint::Checkpoint> {
	let format = CheckpointFormat::of_path(path).unwrap_or(CheckpointFormat::Safetensors);
	match checkpoint::read_checkpoint_with(path, format, bytes, read) {
		Ok(checkpoint) => Some(checkpoint),
		Err(error) => {
			let source = map.add(path, "");
			diagnostics.push(sinnd::diag::Diagnostic::new(
				sinnd::diag::Code::CheckpointInvalid,
				sinnd::source::Span::at(source, 0),
				format!("the checkpoint cannot be read: {error}"),
			));
			None
		}
	}
}

/// Loads, checks and elaborates the root file and exports the selected model.
fn export_model(
	options: &Options,
	export: &ExportOptions,
	content: Vec<u8>,
	host: &mut dyn Host,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<export::Exported> {
	let program =
		load_program(&root_path(&options.input), content, host.loader(), map, diagnostics);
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
	let overrides = parse_defines(&options.defines, map, diagnostics);
	let model = program.select_model(options.model.as_deref(), diagnostics)?;
	let graph = elaborate(&program, &semantics, model, &overrides, diagnostics)?;
	export::export(&program, &semantics, &graph, map, export, diagnostics)
}
