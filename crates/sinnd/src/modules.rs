//! Modules and imports (spec §4): loads the root file and everything it imports into a
//! [`Program`], builds the [`Scope`] of every module (own definitions, imported names, aliases and
//! the implicit `std.core`) and selects the model to instantiate.
//!
//! Files are read through a [`SourceLoader`], so the library does no I/O: apps pass a file system
//! loader, tests a [`MemoryLoader`]. The standard library is embedded. Every module is loaded once,
//! so import cycles are harmless.

pub mod path;

use crate::ast::{Definition, DefinitionKind, ImportItems, Module as ModuleName};
use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::parser::{Parsed, parse};
use crate::semantics::builtins::Builtin;
use crate::source::{SourceId, SourceMap, Span};
use path::{check_import_path, join_import_path, normalize_path};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;

/// Why a [`SourceLoader`] could not load a file. The cases are coarse on purpose: system error
/// texts differ between platforms and must not reach diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadError {
	NotFound,
	PermissionDenied,
	/// Any other failure.
	Failed,
}

impl fmt::Display for LoadError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(match self {
			LoadError::NotFound => "file not found",
			LoadError::PermissionDenied => "permission denied",
			LoadError::Failed => "read error",
		})
	}
}

/// Reads imported files.
pub trait SourceLoader {
	/// Returns the content of the file at `path`, a normalized `/`-separated path built from the
	/// root path given to [`load_program`] (see [`path::join_import_path`]).
	///
	/// @param[in] path - path of the file
	fn load(&mut self, path: &str) -> Result<Vec<u8>, LoadError>;
}

/// A [`SourceLoader`] over files held in memory, for tests and embedders.
#[derive(Debug, Clone, Default)]
pub struct MemoryLoader {
	files: BTreeMap<String, Vec<u8>>,
}

impl MemoryLoader {
	/// Creates an empty loader.
	pub fn new() -> Self {
		MemoryLoader::default()
	}

	/// Adds a file; `path` is normalized first.
	///
	/// @param[in] path - `/`-separated path
	/// @param[in] content - file content
	pub fn insert(&mut self, path: &str, content: impl Into<Vec<u8>>) {
		self.files.insert(normalize_path(path), content.into());
	}
}

impl SourceLoader for MemoryLoader {
	fn load(&mut self, path: &str) -> Result<Vec<u8>, LoadError> {
		self.files.get(path).cloned().ok_or(LoadError::NotFound)
	}
}

/// A module of the standard library (spec App. B), embedded in the library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StdModule {
	Core,
	Nn,
}

impl StdModule {
	/// All standard library modules.
	pub const ALL: &'static [StdModule] = &[StdModule::Core, StdModule::Nn];

	/// Returns the dotted module name, e.g. `std.nn`.
	pub fn name(self) -> &'static str {
		match self {
			StdModule::Core => "std.core",
			StdModule::Nn => "std.nn",
		}
	}

	/// Returns the file name used in diagnostics.
	pub fn file_name(self) -> &'static str {
		match self {
			StdModule::Core => "std/core.sinnd",
			StdModule::Nn => "std/nn.sinnd",
		}
	}

	/// Returns the embedded source text.
	pub fn source(self) -> &'static str {
		match self {
			StdModule::Core => include_str!("../std/core.sinnd"),
			StdModule::Nn => include_str!("../std/nn.sinnd"),
		}
	}

	/// Returns the module with the dotted name `name`, if any.
	///
	/// @param[in] name - dotted module name
	pub fn from_name(name: &str) -> Option<StdModule> {
		StdModule::ALL.iter().copied().find(|module| module.name() == name)
	}
}

/// A file of `std/decomp/`: layers that replace std ops without a target operator (interop §4.4).
/// Decompositions cannot be imported (spec §4); exporters load them as root files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StdDecomposition {
	/// File name used in diagnostics.
	pub file_name: &'static str,
	/// Embedded source text.
	pub source: &'static str,
}

/// All decomposition files: those of `std.core` ops, then those of `std.nn` ops.
pub const STD_DECOMPOSITIONS: &[StdDecomposition] = &[
	StdDecomposition {
		file_name: "std/decomp/core.sinnd",
		source: include_str!("../std/decomp/core.sinnd"),
	},
	StdDecomposition {
		file_name: "std/decomp/nn.sinnd",
		source: include_str!("../std/decomp/nn.sinnd"),
	},
];

/// Identity of a module: a standard library module or a file by normalized path.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModuleKey {
	Std(StdModule),
	File(String),
}

impl ModuleKey {
	/// Returns the module name for messages: `std.nn` or the file path.
	pub fn display_name(&self) -> &str {
		match self {
			ModuleKey::Std(module) => module.name(),
			ModuleKey::File(path) => path,
		}
	}
}

/// Index of a module in its [`Program`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModuleId(usize);

/// A top-level definition: its module and its index in the module's definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DefinitionId {
	pub module: ModuleId,
	pub index: usize,
}

/// One loaded module.
#[derive(Debug, Clone)]
pub struct Module {
	pub key: ModuleKey,
	pub source: SourceId,
	/// The parsed file; empty if the file is not valid UTF-8.
	pub parsed: Parsed,
	/// Module of every import of `parsed.file.imports`, `None` where it could not be loaded.
	pub imports: Vec<Option<ModuleId>>,
	pub scope: Scope,
}

/// A name made visible by an import.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImportedName {
	pub definition: DefinitionId,
	/// The selected name, or the whole import that provides all public names.
	pub span: Span,
}

/// An `import ... as alias`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alias {
	pub module: ModuleId,
	pub span: Span,
}

/// Top-level names visible in one module (spec §4). Lookup order: own definitions, then names of
/// explicit imports, then `std.core`, so explicit imports hide `std.core` names.
#[derive(Debug, Clone, Default)]
pub struct Scope {
	/// Own definitions (public and private); the first of duplicate names.
	definitions: BTreeMap<String, usize>,
	/// Unqualified names of explicit imports; more than one entry makes the name ambiguous.
	imported: BTreeMap<String, Vec<ImportedName>>,
	/// Public names of the implicit `std.core`; empty in `std.core` itself.
	core: BTreeMap<String, DefinitionId>,
	aliases: BTreeMap<String, Alias>,
}

/// Result of an unqualified name lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lookup<'a> {
	Found(DefinitionId),
	/// Several explicit imports provide the name (spec §4): using it unqualified is an error.
	Ambiguous(&'a [ImportedName]),
	NotFound,
}

/// Result of a qualified lookup `alias.Name`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualifiedLookup {
	Found(DefinitionId),
	/// The module defines the name, but it is private.
	Private(DefinitionId),
	/// The module does not define the name.
	NotFound(ModuleId),
	/// The qualifier is no alias of this file.
	UnknownAlias,
}

impl Scope {
	/// Looks up an unqualified name.
	///
	/// @param[in] module - module of this scope
	/// @param[in] name - name to look up
	pub fn lookup(&self, module: ModuleId, name: &str) -> Lookup<'_> {
		if let Some(&index) = self.definitions.get(name) {
			return Lookup::Found(DefinitionId { module, index });
		}
		match self.imported.get(name).map(Vec::as_slice) {
			Some([single]) => Lookup::Found(single.definition),
			Some(several) if !several.is_empty() => Lookup::Ambiguous(several),
			_ => self.core.get(name).map_or(Lookup::NotFound, |&id| Lookup::Found(id)),
		}
	}

	/// Returns the alias `name`, if this file has it.
	///
	/// @param[in] name - alias name
	pub fn alias(&self, name: &str) -> Option<Alias> {
		self.aliases.get(name).copied()
	}
}

/// The root file and all modules it imports, directly or indirectly.
#[derive(Debug, Clone)]
pub struct Program {
	modules: Vec<Module>,
	/// Public and private definitions by name, per module, for qualified lookups.
	definitions_by_name: Vec<BTreeMap<String, usize>>,
}

impl Program {
	/// Returns the root module.
	pub fn root(&self) -> ModuleId {
		ModuleId(0)
	}

	/// Returns all modules; the root comes first.
	pub fn modules(&self) -> &[Module] {
		&self.modules
	}

	/// Returns a module, or `None` for an id of another program.
	///
	/// @param[in] id - module id
	pub fn module(&self, id: ModuleId) -> Option<&Module> {
		self.modules.get(id.0)
	}

	/// Returns the ids of all definitions of all modules, module by module in source order.
	pub fn definition_ids(&self) -> impl Iterator<Item = DefinitionId> + '_ {
		self.modules.iter().enumerate().flat_map(|(module, loaded)| {
			let count = loaded.parsed.file.definitions.len();
			(0..count).map(move |index| DefinitionId { module: ModuleId(module), index })
		})
	}

	/// Returns a definition, or `None` for an id of another program.
	///
	/// @param[in] id - definition id
	pub fn definition(&self, id: DefinitionId) -> Option<&Definition> {
		self.module(id.module)?.parsed.file.definitions.get(id.index)
	}

	/// Returns the definition `name` of a standard library module, if the program loaded it.
	///
	/// @param[in] module - standard library module
	/// @param[in] name - definition name
	pub fn std_definition(&self, module: StdModule, name: &str) -> Option<DefinitionId> {
		let index = self.modules.iter().position(|m| m.key == ModuleKey::Std(module))?;
		let id = ModuleId(index);
		let definition =
			self.module(id)?.parsed.file.definitions.iter().position(|d| d.name.name == name)?;
		Some(DefinitionId { module: id, index: definition })
	}

	/// Looks up an unqualified name as seen from `module`.
	///
	/// @param[in] module - module where the name is used
	/// @param[in] name - name to look up
	pub fn lookup(&self, module: ModuleId, name: &str) -> Lookup<'_> {
		self.module(module).map_or(Lookup::NotFound, |m| m.scope.lookup(module, name))
	}

	/// Looks up `alias.name` as seen from `module`.
	///
	/// @param[in] module - module where the name is used
	/// @param[in] alias - qualifier
	/// @param[in] name - name in the aliased module
	pub fn lookup_qualified(&self, module: ModuleId, alias: &str, name: &str) -> QualifiedLookup {
		let Some(alias) = self.module(module).and_then(|m| m.scope.alias(alias)) else {
			return QualifiedLookup::UnknownAlias;
		};
		match self.definitions_by_name.get(alias.module.0).and_then(|names| names.get(name)) {
			Some(&index) => {
				let id = DefinitionId { module: alias.module, index };
				if is_private(name) {
					QualifiedLookup::Private(id)
				} else {
					QualifiedLookup::Found(id)
				}
			}
			None => QualifiedLookup::NotFound(alias.module),
		}
	}

	/// Selects the model to instantiate from the root file (spec §4): the model `name`, or without
	/// a name the only model of the root file. Reports an error if there is no such model.
	///
	/// @param[in] name - model name, `None` to select the only model
	/// @param[in,out] diagnostics - receives selection errors
	pub fn select_model(
		&self,
		name: Option<&str>,
		diagnostics: &mut Diagnostics,
	) -> Option<DefinitionId> {
		let root = self.module(self.root())?;
		let file_name = root.key.display_name();
		let definitions = &root.parsed.file.definitions;
		let id = |index| DefinitionId { module: self.root(), index };
		let models: Vec<_> = definitions
			.iter()
			.enumerate()
			.filter(|(_, definition)| definition.kind == DefinitionKind::Model)
			.collect();
		let model_list = || {
			let names: Vec<_> = models.iter().map(|(_, d)| format!("`{}`", d.name.name)).collect();
			format!("models in `{file_name}`: {}", names.join(", "))
		};
		let Some(name) = name else {
			return match models.as_slice() {
				[(index, _)] => Some(id(*index)),
				[] => {
					diagnostics.push(
						Diagnostic::new(
							Code::NoModel,
							Span::at(root.source, 0),
							format!("`{file_name}` defines no `model`"),
						)
						.with_help("mark the entry point with `model` instead of `layer`"),
					);
					None
				}
				[(_, first), rest @ ..] => {
					let mut diagnostic = Diagnostic::new(
						Code::SeveralModels,
						first.name.span,
						format!("`{file_name}` defines several models"),
					);
					for (_, other) in rest {
						diagnostic = diagnostic.with_label(other.name.span, "another model");
					}
					diagnostics.push(diagnostic.with_help("select one with `-m <name>`"));
					None
				}
			};
		};
		match self.definitions_by_name.first().and_then(|names| names.get(name)) {
			Some(&index) => {
				let definition = definitions.get(index)?;
				if definition.kind == DefinitionKind::Model {
					return Some(id(index));
				}
				let mut diagnostic = Diagnostic::new(
					Code::NotAModel,
					definition.name.span,
					format!("`{name}` is a `{}`, not a `model`", definition.kind.as_str()),
				);
				diagnostic = if models.is_empty() {
					diagnostic.with_help(format!("declare it as `model {name}` to instantiate it"))
				} else {
					diagnostic.with_note(model_list())
				};
				diagnostics.push(diagnostic);
				None
			}
			None => {
				let mut diagnostic = Diagnostic::new(
					Code::UnknownModel,
					Span::at(root.source, 0),
					format!("`{file_name}` defines no model `{name}`"),
				);
				if !models.is_empty() {
					diagnostic = diagnostic.with_note(model_list());
				}
				diagnostics.push(diagnostic);
				None
			}
		}
	}

	/// Selects the `layer` or `model` `name` of the root file for its definition view (spec §2).
	/// Reports an error if the root file has no such definition or it is an `op`.
	///
	/// @param[in] name - definition name
	/// @param[in,out] diagnostics - receives selection errors
	pub fn select_definition(
		&self,
		name: &str,
		diagnostics: &mut Diagnostics,
	) -> Option<DefinitionId> {
		let root = self.module(self.root())?;
		let file_name = root.key.display_name();
		let definitions = &root.parsed.file.definitions;
		let Some(&index) = self.definitions_by_name.first().and_then(|names| names.get(name))
		else {
			let names: Vec<_> = definitions
				.iter()
				.filter(|definition| definition.kind != DefinitionKind::Op)
				.map(|definition| format!("`{}`", definition.name.name))
				.collect();
			let mut diagnostic = Diagnostic::new(
				Code::UnknownDefinition,
				Span::at(root.source, 0),
				format!("`{file_name}` defines no layer `{name}`"),
			);
			if !names.is_empty() {
				diagnostic = diagnostic
					.with_note(format!("layers and models in `{file_name}`: {}", names.join(", ")));
			}
			diagnostics.push(diagnostic);
			return None;
		};
		let definition = definitions.get(index)?;
		if definition.kind == DefinitionKind::Op {
			diagnostics.push(
				Diagnostic::new(
					Code::OpHasNoChart,
					definition.name.span,
					format!("`{name}` is an `op`, which has no definition view"),
				)
				.with_help("draw a layer or model that applies it"),
			);
			return None;
		}
		Some(DefinitionId { module: self.root(), index })
	}
}

/// Returns `true` for names that are private to their file (spec §4).
fn is_private(name: &str) -> bool {
	name.starts_with('_')
}

/// Loads the root file `root_path` with content `root_content` and every module it imports,
/// directly or indirectly, adds their texts to `map` and reports lexical, syntax and import errors
/// and shadowing warnings to `diagnostics`. Never fails: modules that cannot be loaded are left
/// out and reported at their import.
///
/// `root_path` is the root file's name for messages and the base of its relative imports. Apps
/// pass it with `/` separators (it is normalized here); a name without directory, such as
/// `<stdin>`, resolves imports against the current directory of the loader.
///
/// @param[in] root_path - path of the root file
/// @param[in] root_content - content of the root file
/// @param[in,out] loader - reads imported files
/// @param[in,out] map - receives the texts of all loaded files
/// @param[in,out] diagnostics - receives all problems
pub fn load_program(
	root_path: &str,
	root_content: Vec<u8>,
	loader: &mut dyn SourceLoader,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Program {
	load(root_path, root_content, Vec::new(), loader, map, diagnostics, false).0
}

/// Loads the root file like [`load_program`], and the files `extra` (path and content, paths like
/// `root_path`) as further modules of the same program, each with its imports. They add no names
/// to the root file. Tools load the files of rewrite rules this way (spec §15.3), so rules and
/// model share one program. Returns the program and the module of every extra file; a file given
/// twice, or equal to the root file or one of its imports, is loaded once.
///
/// @param[in] root_path - path of the root file
/// @param[in] root_content - content of the root file
/// @param[in] extra - path and content of every further file
/// @param[in,out] loader - reads imported files
/// @param[in,out] map - receives the texts of all loaded files
/// @param[in,out] diagnostics - receives all problems
pub fn load_program_with(
	root_path: &str,
	root_content: Vec<u8>,
	extra: Vec<(String, Vec<u8>)>,
	loader: &mut dyn SourceLoader,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> (Program, Vec<ModuleId>) {
	load(root_path, root_content, extra, loader, map, diagnostics, false)
}

/// Loads a file of `std/decomp/` as root, like [`load_program`]. Its layers replace the std ops of
/// the same name by design (interop §4.4), so shadowing `std.core` is not reported for them.
///
/// @param[in] file - the decomposition file
/// @param[in,out] map - receives the texts of all loaded files
/// @param[in,out] diagnostics - receives all problems
pub fn load_decomposition(
	file: &StdDecomposition,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Program {
	let content = file.source.as_bytes().to_vec();
	load(file.file_name, content, Vec::new(), &mut MemoryLoader::new(), map, diagnostics, true).0
}

fn load(
	root_path: &str,
	root_content: Vec<u8>,
	extra: Vec<(String, Vec<u8>)>,
	loader: &mut dyn SourceLoader,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
	root_replaces_std: bool,
) -> (Program, Vec<ModuleId>) {
	let mut loading =
		Loading { modules: Vec::new(), by_key: BTreeMap::new(), loader, map, diagnostics };
	let root_key = ModuleKey::File(normalize_path(root_path));
	loading.add(root_key, root_content);
	let mut extra_modules = Vec::with_capacity(extra.len());
	for (path, content) in extra {
		let key = ModuleKey::File(normalize_path(&path));
		let module = match loading.by_key.get(&key) {
			Some(Ok(id)) => *id,
			_ => loading.add(key, content),
		};
		extra_modules.push(module);
	}
	// spec §4: `std.core` is always imported implicitly
	let core = loading.get_or_load_std(StdModule::Core);
	let mut queue: VecDeque<ModuleId> = (0..loading.modules.len()).map(ModuleId).collect();
	while let Some(id) = queue.pop_front() {
		let Some(module) = loading.modules.get(id.0) else { continue };
		let requests: Vec<_> = module
			.parsed
			.file
			.imports
			.iter()
			.map(|import| (import.module.clone(), import.span))
			.collect();
		let importer = module.key.clone();
		let mut targets = Vec::with_capacity(requests.len());
		for (name, span) in requests {
			let count = loading.modules.len();
			let target = loading.resolve(&importer, &name, span);
			if loading.modules.len() > count {
				queue.extend((count..loading.modules.len()).map(ModuleId));
			}
			targets.push(target);
		}
		if let Some(module) = loading.modules.get_mut(id.0) {
			module.imports = targets;
		}
	}
	let Loading { mut modules, diagnostics, .. } = loading;
	let definitions_by_name: Vec<_> =
		modules.iter().map(|module| definitions_by_name(module, diagnostics)).collect();
	let core = core.filter(|&id| modules.get(id.0).is_some());
	let scopes: Vec<_> = (0..modules.len())
		.map(|index| {
			let replaces_std = root_replaces_std && index == 0;
			let id = ModuleId(index);
			build_scope(&modules, &definitions_by_name, id, core, replaces_std, diagnostics)
		})
		.collect();
	for (module, scope) in modules.iter_mut().zip(scopes) {
		module.scope = scope;
	}
	(Program { modules, definitions_by_name }, extra_modules)
}

/// State while modules are being loaded.
struct Loading<'a> {
	modules: Vec<Module>,
	/// Loaded modules and files that failed to load, by key.
	by_key: BTreeMap<ModuleKey, Result<ModuleId, LoadError>>,
	loader: &'a mut dyn SourceLoader,
	map: &'a mut SourceMap,
	diagnostics: &'a mut Diagnostics,
}

impl Loading<'_> {
	/// Adds a module with its content and parses it.
	fn add(&mut self, key: ModuleKey, content: Vec<u8>) -> ModuleId {
		let file_name = match &key {
			ModuleKey::Std(module) => module.file_name().to_owned(),
			ModuleKey::File(path) => path.clone(),
		};
		let errors = self.diagnostics.error_count();
		let source = self.map.add_checked(file_name, content, self.diagnostics);
		// a file with invalid UTF-8 is not lexed: its replacement characters give follow-up errors
		let parsed = if self.diagnostics.error_count() > errors {
			let file = crate::ast::File { imports: Vec::new(), definitions: Vec::new() };
			Parsed { file, comments: Vec::new() }
		} else {
			parse(source, self.map.text(source), self.diagnostics)
		};
		let id = ModuleId(self.modules.len());
		self.by_key.insert(key.clone(), Ok(id));
		self.modules.push(Module {
			key,
			source,
			parsed,
			imports: Vec::new(),
			scope: Scope::default(),
		});
		id
	}

	fn get_or_load_std(&mut self, module: StdModule) -> Option<ModuleId> {
		let key = ModuleKey::Std(module);
		match self.by_key.get(&key) {
			Some(result) => result.ok(),
			None => Some(self.add(key, module.source().as_bytes().to_vec())),
		}
	}

	/// Returns the module of one import of `importer`, loading it if needed, or reports why there
	/// is none.
	fn resolve(&mut self, importer: &ModuleKey, name: &ModuleName, span: Span) -> Option<ModuleId> {
		match name {
			ModuleName::Path(parts) => {
				let dotted: Vec<_> = parts.iter().map(|part| part.name.as_str()).collect();
				let dotted = dotted.join(".");
				let module_span = match (parts.first(), parts.last()) {
					(Some(first), Some(last)) => first.span.to(last.span),
					_ => span,
				};
				let Some(module) = StdModule::from_name(&dotted) else {
					self.diagnostics.push(
						Diagnostic::new(
							Code::UnknownModule,
							module_span,
							format!("unknown module `{dotted}`"),
						)
						.with_note("the standard library modules are `std.core` and `std.nn`")
						.with_help("import a file with a string, e.g. `import \"blocks.sinnd\"`"),
					);
					return None;
				};
				self.get_or_load_std(module)
			}
			ModuleName::File(file) => {
				let ModuleKey::File(importer_path) = importer else {
					self.diagnostics.push(Diagnostic::new(
						Code::InvalidImportPath,
						file.span,
						"standard library modules cannot import files",
					));
					return None;
				};
				if let Err(error) = check_import_path(&file.value) {
					self.diagnostics.push(
						Diagnostic::new(
							Code::InvalidImportPath,
							file.span,
							format!("invalid import path `{}`", file.value.escape_debug()),
						)
						.with_note(error.to_string()),
					);
					return None;
				}
				let path = join_import_path(importer_path, &file.value);
				let key = ModuleKey::File(path.clone());
				let loaded = match self.by_key.get(&key) {
					Some(&result) => result,
					None => match self.loader.load(&path) {
						Ok(content) => Ok(self.add(key, content)),
						Err(error) => {
							self.by_key.insert(key, Err(error));
							Err(error)
						}
					},
				};
				match loaded {
					Ok(id) => Some(id),
					Err(error) => {
						self.diagnostics.push(Diagnostic::new(
							Code::ImportNotLoaded,
							file.span,
							format!("cannot load `{path}`: {error}"),
						));
						None
					}
				}
			}
		}
	}
}

/// Returns the own definitions of a module by name and reports duplicate names; the first
/// definition of a name wins.
fn definitions_by_name(module: &Module, diagnostics: &mut Diagnostics) -> BTreeMap<String, usize> {
	let definitions = &module.parsed.file.definitions;
	let mut by_name = BTreeMap::new();
	for (index, definition) in definitions.iter().enumerate() {
		let name = &definition.name;
		match by_name.get(&name.name).and_then(|&first: &usize| definitions.get(first)) {
			Some(first) => diagnostics.push(
				Diagnostic::new(
					Code::DuplicateDefinition,
					name.span,
					format!("`{}` is defined more than once", name.name),
				)
				.with_label(first.name.span, "first definition"),
			),
			None => {
				by_name.insert(name.name.clone(), index);
			}
		}
	}
	by_name
}

/// Builds the scope of module `id` and reports errors of its imports and shadowing warnings.
fn build_scope(
	modules: &[Module],
	by_name: &[BTreeMap<String, usize>],
	id: ModuleId,
	core: Option<ModuleId>,
	replaces_std: bool,
	diagnostics: &mut Diagnostics,
) -> Scope {
	let mut scope = Scope::default();
	let (Some(module), Some(own)) = (modules.get(id.0), by_name.get(id.0)) else { return scope };
	scope.definitions = own.clone();
	if let Some(core) = core.filter(|&core| core != id) {
		for (name, &index) in by_name.get(core.0).into_iter().flatten() {
			if !is_private(name) {
				scope.core.insert(name.clone(), DefinitionId { module: core, index });
			}
		}
	}
	let display_name =
		|target: ModuleId| modules.get(target.0).map_or("", |m| m.key.display_name());
	let mut aliases = Vec::new();
	for (import, &target) in module.parsed.file.imports.iter().zip(&module.imports) {
		let Some(target) = target else { continue };
		let target_names = by_name.get(target.0);
		let definition_id = |index| DefinitionId { module: target, index };
		match &import.items {
			ImportItems::All => {
				for (name, &index) in target_names.into_iter().flatten() {
					if !is_private(name) {
						let imported =
							ImportedName { definition: definition_id(index), span: import.span };
						add_imported(&mut scope, name, imported, diagnostics);
					}
				}
			}
			ImportItems::Names(names) => {
				for name in names {
					match target_names.and_then(|names| names.get(&name.name)) {
						None => diagnostics.push(Diagnostic::new(
							Code::UnknownImportedName,
							name.span,
							format!("`{}` is not defined in `{}`", name.name, display_name(target)),
						)),
						Some(_) if is_private(&name.name) => diagnostics.push(
							Diagnostic::new(
								Code::PrivateImportedName,
								name.span,
								format!("`{}` is private to `{}`", name.name, display_name(target)),
							)
							.with_note(
								"names starting with `_` are visible only in their own file",
							),
						),
						Some(&index) => {
							let imported =
								ImportedName { definition: definition_id(index), span: name.span };
							add_imported(&mut scope, &name.name, imported, diagnostics);
						}
					}
				}
			}
			ImportItems::Alias(alias) => aliases.push((alias, target)),
		}
	}
	for (alias, target) in aliases {
		let conflict = if let Some(previous) = scope.aliases.get(&alias.name) {
			if previous.module == target {
				continue;
			}
			Some((
				format!(
					"alias `{}` is already used for `{}`",
					alias.name,
					display_name(previous.module)
				),
				previous.span,
				"first use",
			))
		} else if let Some(definition) = scope
			.definitions
			.get(&alias.name)
			.and_then(|&index| module.parsed.file.definitions.get(index))
		{
			Some((
				format!("alias `{}` is also the name of a definition", alias.name),
				definition.name.span,
				"definition",
			))
		} else {
			scope.imported.get(&alias.name).and_then(|names| names.first()).map(|imported| {
				(
					format!("alias `{}` is also an imported name", alias.name),
					imported.span,
					"imported here",
				)
			})
		};
		match conflict {
			Some((message, span, label)) => diagnostics.push(
				Diagnostic::new(Code::AliasConflict, alias.span, message).with_label(span, label),
			),
			None => {
				scope
					.aliases
					.insert(alias.name.clone(), Alias { module: target, span: alias.span });
			}
		}
	}
	// spec §4: a local definition shadows an imported name; tools should warn
	for (index, definition) in module.parsed.file.definitions.iter().enumerate() {
		let name = &definition.name;
		if own.get(&name.name) != Some(&index) {
			continue;
		}
		let local = DefinitionId { module: id, index };
		let shadowed = scope
			.imported
			.get(&name.name)
			.and_then(|imported| imported.iter().find(|imported| imported.definition != local));
		let diagnostic = if let Some(imported) = shadowed {
			Diagnostic::new(
				Code::ShadowedImport,
				name.span,
				format!(
					"`{}` shadows the imported `{}` of `{}`",
					name.name,
					name.name,
					display_name(imported.definition.module)
				),
			)
			.with_label(imported.span, "imported here")
		} else if !replaces_std && scope.core.get(&name.name).is_some_and(|&core| core != local) {
			Diagnostic::new(
				Code::ShadowedImport,
				name.span,
				format!("`{}` shadows `{}` of `std.core`", name.name, name.name),
			)
		} else if Builtin::from_name(&name.name).is_some() {
			// spec §4, §6.4: builtins rank like `std.core` names
			Diagnostic::new(
				Code::ShadowedImport,
				name.span,
				format!("`{}` shadows the builtin `{}`", name.name, name.name),
			)
		} else {
			continue;
		};
		diagnostics.push(diagnostic.with_help("rename it if the imported name is meant"));
	}
	scope
}

/// Adds an unqualified imported name; an import providing the same definition again is merged.
/// Warns if the name hides a `std.core` name (explicit imports take precedence over it).
fn add_imported(
	scope: &mut Scope,
	name: &str,
	imported: ImportedName,
	diagnostics: &mut Diagnostics,
) {
	let entries = scope.imported.entry(name.to_owned()).or_default();
	if entries.iter().any(|entry| entry.definition == imported.definition) {
		return;
	}
	let first = entries.is_empty();
	entries.push(imported);
	let hides_core = scope.core.get(name).is_some_and(|&core| core != imported.definition);
	if first && !scope.definitions.contains_key(name) {
		let hidden = if hides_core {
			Some(format!("`{name}` of `std.core`"))
		} else {
			Builtin::from_name(name).map(|_| format!("the builtin `{name}`"))
		};
		if let Some(hidden) = hidden {
			diagnostics.push(
				Diagnostic::new(
					Code::ShadowedImport,
					imported.span,
					format!("imported `{name}` shadows {hidden}"),
				)
				.with_help(format!("import selected names to keep {hidden}")),
			);
		}
	}
}

#[cfg(test)]
mod tests;
