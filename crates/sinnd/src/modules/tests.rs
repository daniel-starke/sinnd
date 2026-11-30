//! Tests of module loading (spec §4): resolution of std and file imports, visibility, shadowing,
//! ambiguity, aliases, cycles and model selection, all over an in-memory loader.

use super::*;
use crate::diag::{Severity, render_all};

struct Loaded {
	program: Program,
	map: SourceMap,
	diagnostics: Diagnostics,
}

impl Loaded {
	fn codes(&self) -> Vec<Code> {
		self.diagnostics.items().iter().map(|d| d.code).collect()
	}

	fn rendered(&self) -> String {
		render_all(&self.map, &self.diagnostics)
	}

	fn assert_clean(&self) {
		assert!(self.diagnostics.items().is_empty(), "{}", self.rendered());
	}

	/// Name and module of the definition `name` resolves to from the root.
	fn resolve(&self, name: &str) -> Option<(String, String)> {
		match self.program.lookup(self.program.root(), name) {
			Lookup::Found(id) => Some(self.describe(id)),
			_ => None,
		}
	}

	fn describe(&self, id: DefinitionId) -> (String, String) {
		let definition = self.program.definition(id).unwrap();
		let module = self.program.module(id.module).unwrap();
		(definition.name.name.clone(), module.key.display_name().to_owned())
	}
}

/// Loads `files[0]` as root; the other files are available to the loader.
fn load(files: &[(&str, &str)]) -> Loaded {
	let mut loader = MemoryLoader::new();
	for (path, text) in files {
		loader.insert(path, *text);
	}
	let (root_path, root_text) = files[0];
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let content = root_text.as_bytes().to_vec();
	let program = load_program(root_path, content, &mut loader, &mut map, &mut diagnostics);
	Loaded { program, map, diagnostics }
}

const IDENTITY_LAYER: &str = "(x) -> y {\n    y = x\n}\n";

fn layer(name: &str) -> String {
	format!("layer {name}{IDENTITY_LAYER}")
}

#[test]
fn std_modules_load_without_diagnostics() {
	let loaded = load(&[("a.sinnd", "import std.nn\nimport std.core\n")]);
	loaded.assert_clean();
	let keys: Vec<_> = loaded.program.modules().iter().map(|m| m.key.display_name()).collect();
	assert_eq!(keys, ["a.sinnd", "std.core", "std.nn"]);
}

#[test]
fn std_core_is_imported_implicitly_4() {
	let loaded = load(&[("a.sinnd", &layer("A"))]);
	loaded.assert_clean();
	assert_eq!(loaded.resolve("Identity"), Some(("Identity".into(), "std.core".into())));
	assert_eq!(loaded.resolve("ReLU"), None);
	assert_eq!(loaded.resolve("A"), Some(("A".into(), "a.sinnd".into())));
}

#[test]
fn import_forms_4() {
	let b = layer("B") + &layer("B2");
	let c = layer("C") + &layer("_Hidden");
	let loaded = load(&[
		("m/a.sinnd", "import std.nn as nn\nimport \"lib/b.sinnd\": B\nimport \"../c.sinnd\"\n"),
		("m/lib/b.sinnd", &b),
		("c.sinnd", &c),
	]);
	loaded.assert_clean();
	let root = loaded.program.root();
	assert_eq!(loaded.resolve("ReLU"), None);
	match loaded.program.lookup_qualified(root, "nn", "ReLU") {
		QualifiedLookup::Found(id) => assert_eq!(loaded.describe(id).1, "std.nn"),
		other => panic!("{other:?}"),
	}
	assert!(matches!(
		loaded.program.lookup_qualified(root, "nn", "Missing"),
		QualifiedLookup::NotFound(_)
	));
	assert_eq!(loaded.program.lookup_qualified(root, "xx", "ReLU"), QualifiedLookup::UnknownAlias);
	assert_eq!(loaded.resolve("B"), Some(("B".into(), "m/lib/b.sinnd".into())));
	assert_eq!(loaded.resolve("B2"), None);
	assert_eq!(loaded.resolve("C"), Some(("C".into(), "c.sinnd".into())));
	// spec §4: private names are not imported
	assert_eq!(loaded.resolve("_Hidden"), None);
}

#[test]
fn private_names_are_private_through_aliases_4() {
	let c = layer("_Hidden");
	let loaded = load(&[("a.sinnd", "import \"c.sinnd\" as c\n"), ("c.sinnd", &c)]);
	loaded.assert_clean();
	let root = loaded.program.root();
	assert!(matches!(
		loaded.program.lookup_qualified(root, "c", "_Hidden"),
		QualifiedLookup::Private(_)
	));
}

#[test]
fn imports_are_not_reexported_4() {
	let b = format!("import \"c.sinnd\"\n{}", layer("B"));
	let c = layer("C");
	let loaded = load(&[("a.sinnd", "import \"b.sinnd\"\n"), ("b.sinnd", &b), ("c.sinnd", &c)]);
	loaded.assert_clean();
	assert!(loaded.resolve("B").is_some());
	assert_eq!(loaded.resolve("C"), None);
}

#[test]
fn import_cycles_are_allowed() {
	let a = format!("import \"b.sinnd\"\n{}", layer("A"));
	let b = format!("import \"a.sinnd\"\n{}", layer("B"));
	let loaded = load(&[("a.sinnd", &a), ("b.sinnd", &b)]);
	loaded.assert_clean();
	assert_eq!(loaded.program.modules().len(), 3);
	let b = loaded.program.modules().iter().position(|m| m.key.display_name() == "b.sinnd");
	let b = ModuleId(b.unwrap());
	assert!(matches!(loaded.program.lookup(b, "A"), Lookup::Found(id) if id.module == ModuleId(0)));
}

#[test]
fn each_file_is_loaded_once() {
	let b = layer("B");
	let loaded = load(&[
		("a.sinnd", "import \"x/b.sinnd\"\nimport \"./x/../x/b.sinnd\": B\n"),
		("x/b.sinnd", &b),
	]);
	loaded.assert_clean();
	assert_eq!(loaded.program.modules().len(), 3);
	assert!(loaded.resolve("B").is_some());
}

#[test]
fn same_name_from_two_imports_is_ambiguous_4() {
	let x = layer("X");
	let loaded = load(&[
		("a.sinnd", "import \"b.sinnd\"\nimport \"c.sinnd\": X\n"),
		("b.sinnd", &x),
		("c.sinnd", &x),
	]);
	loaded.assert_clean();
	match loaded.program.lookup(loaded.program.root(), "X") {
		Lookup::Ambiguous(names) => assert_eq!(names.len(), 2),
		other => panic!("{other:?}"),
	}
}

#[test]
fn same_definition_from_two_imports_is_not_ambiguous() {
	let loaded = load(&[("a.sinnd", "import std.nn\nimport std.nn: ReLU\nimport std.core\n")]);
	loaded.assert_clean();
	assert!(loaded.resolve("ReLU").is_some());
	assert!(loaded.resolve("Identity").is_some());
}

#[test]
fn local_definition_shadows_import_with_warning_4() {
	let loaded = load(&[("a.sinnd", "import std.nn\nop ReLU(x) -> y\nop Identity(x) -> y\n")]);
	assert_eq!(loaded.codes(), [Code::ShadowedImport, Code::ShadowedImport]);
	assert!(loaded.diagnostics.items().iter().all(|d| d.severity == Severity::Warning));
	assert_eq!(loaded.resolve("ReLU"), Some(("ReLU".into(), "a.sinnd".into())));
	assert_eq!(loaded.resolve("Identity"), Some(("Identity".into(), "a.sinnd".into())));
}

#[test]
fn explicit_import_hides_std_core_with_warning() {
	let loaded = load(&[("a.sinnd", "import \"b.sinnd\"\n"), ("b.sinnd", "op Identity(x) -> y\n")]);
	// one warning at the import in `a.sinnd`, one for the local definition in `b.sinnd`
	assert_eq!(loaded.codes(), [Code::ShadowedImport, Code::ShadowedImport]);
	let rendered = loaded.rendered();
	assert!(rendered.contains("a.sinnd:1:1: warning[W0001]: imported `Identity` shadows"));
	assert!(rendered.contains("b.sinnd:1:4: warning[W0001]: `Identity` shadows"), "{rendered}");
	assert_eq!(loaded.resolve("Identity"), Some(("Identity".into(), "b.sinnd".into())));
}

#[test]
fn self_import_does_not_warn() {
	let loaded = load(&[("a.sinnd", "import \"a.sinnd\"\nop A(x) -> y\n")]);
	loaded.assert_clean();
	assert_eq!(loaded.program.modules().len(), 2);
}

#[test]
fn import_errors() {
	let loaded = load(&[(
		"a.sinnd",
		"import std.vision\nimport \"C:/x.sinnd\"\nimport \"missing.sinnd\"\nimport std.nn: Nope\n",
	)]);
	assert_eq!(
		loaded.codes(),
		[
			Code::UnknownModule,
			Code::InvalidImportPath,
			Code::ImportNotLoaded,
			Code::UnknownImportedName
		]
	);
	assert!(loaded.rendered().contains("cannot load `missing.sinnd`: file not found"));
}

#[test]
fn invalid_utf8_in_an_imported_file() {
	let mut loader = MemoryLoader::new();
	loader.insert("b.sinnd", b"op B(x) -> y\n\xff".to_vec());
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let content = b"import \"b.sinnd\"\n".to_vec();
	let program = load_program("a.sinnd", content, &mut loader, &mut map, &mut diagnostics);
	let codes: Vec<_> = diagnostics.items().iter().map(|d| d.code).collect();
	assert_eq!(codes, [Code::InvalidUtf8]);
	assert_eq!(program.lookup(program.root(), "B"), Lookup::NotFound);
}

#[test]
fn alias_conflicts() {
	let root = "import std.nn as m\nimport std.nn as m\nimport std.core as m\n\
		import std.nn as A\nimport std.nn as Identity\nimport \"b.sinnd\"\nimport std.nn as B\n\
		op A(x) -> y\n";
	let loaded = load(&[("a.sinnd", root), ("b.sinnd", "op B(x) -> y\n")]);
	assert_eq!(loaded.codes(), [Code::AliasConflict, Code::AliasConflict, Code::AliasConflict]);
	let rendered = loaded.rendered();
	assert!(rendered.contains("alias `m` is already used for `std.nn`"), "{rendered}");
	assert!(rendered.contains("alias `A` is also the name of a definition"), "{rendered}");
	assert!(rendered.contains("alias `B` is also an imported name"), "{rendered}");
	// `std.core` names are no top-level names of the file, so an alias may hide them
	let scope = &loaded.program.module(loaded.program.root()).unwrap().scope;
	assert!(scope.alias("Identity").is_some());
}

#[test]
fn duplicate_definitions() {
	let text = format!("op A(x) -> y\n{}", layer("A"));
	let loaded = load(&[("a.sinnd", &text)]);
	assert_eq!(loaded.codes(), [Code::DuplicateDefinition]);
	match loaded.program.lookup(loaded.program.root(), "A") {
		Lookup::Found(id) => assert_eq!(id.index, 0),
		other => panic!("{other:?}"),
	}
}

fn select(text: &str, name: Option<&str>) -> (Option<String>, Vec<Code>) {
	let mut loaded = load(&[("a.sinnd", text)]);
	let selected = loaded.program.select_model(name, &mut loaded.diagnostics);
	(selected.map(|id| loaded.describe(id).0), loaded.codes())
}

#[test]
fn model_selection_4() {
	let one = format!("{}model M(x) -> y {{\n    y = L(x)\n}}\n", layer("L"));
	let two = "model M(x) -> y {\n    y = x\n}\nmodel N(x) -> y {\n    y = x\n}\n";
	assert_eq!(select(&one, None), (Some("M".into()), vec![]));
	assert_eq!(select(&one, Some("M")), (Some("M".into()), vec![]));
	assert_eq!(select(&one, Some("L")), (None, vec![Code::NotAModel]));
	assert_eq!(select(&one, Some("X")), (None, vec![Code::UnknownModel]));
	assert_eq!(select(two, None), (None, vec![Code::SeveralModels]));
	assert_eq!(select(two, Some("N")), (Some("N".into()), vec![]));
	assert_eq!(select("op A(x) -> y\n", None), (None, vec![Code::NoModel]));
	// only models of the root file can be selected
	let mut loaded = load(&[("a.sinnd", "import \"b.sinnd\"\n"), ("b.sinnd", two)]);
	assert_eq!(loaded.program.select_model(Some("M"), &mut loaded.diagnostics), None);
	assert_eq!(loaded.codes(), [Code::UnknownModel]);
}

/// Random import graphs with valid and broken imports, aliases and names: loading never panics,
/// terminates, and loads every file at most once.
#[test]
fn random_import_graphs() {
	use crate::testing::{Lcg, random_iterations};
	const PATHS: &[&str] = &["a.sinnd", "b.sinnd", "x/c.sinnd", "x/../d.sinnd", "missing.sinnd"];
	const MODULES: &[&str] = &["std.nn", "std.core", "std.x", "a"];
	const NAMES: &[&str] = &["A", "B", "_C", "ReLU", "Identity", "m"];
	let mut rng = Lcg::new(4);
	// each iteration loads a new import graph with the std modules, so a long run uses a
	// twentieth of the count
	for _ in 0..random_iterations(4000) / 20 {
		let mut loader = MemoryLoader::new();
		let mut root = None;
		// every file but `missing.sinnd` exists; the first is the root
		for path in &PATHS[..4] {
			let mut text = String::new();
			for _ in 0..rng.below(4) {
				let module = if rng.below(2) == 0 {
					let path = *rng.pick(PATHS).unwrap_or(&"a.sinnd");
					format!("\"{path}\"")
				} else {
					(*rng.pick(MODULES).unwrap_or(&"std.nn")).to_owned()
				};
				let name = *rng.pick(NAMES).unwrap_or(&"A");
				let items = match rng.below(3) {
					0 => String::new(),
					1 => format!(" as {name}"),
					_ => format!(": {name}"),
				};
				text.push_str(&format!("import {module}{items}\n"));
			}
			for _ in 0..rng.below(3) {
				let name = *rng.pick(NAMES).unwrap_or(&"A");
				let kind = if rng.below(2) == 0 { "model" } else { "op" };
				text.push_str(&format!("{kind} {name}(x) -> y {{\n}}\n"));
			}
			loader.insert(path, text.as_str());
			root.get_or_insert(text);
		}
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_program(
			"a.sinnd",
			root.unwrap_or_default().into_bytes(),
			&mut loader,
			&mut map,
			&mut diagnostics,
		);
		let mut keys: Vec<_> = program.modules().iter().map(|m| m.key.clone()).collect();
		keys.sort();
		keys.dedup();
		assert_eq!(keys.len(), program.modules().len());
		program.select_model(None, &mut diagnostics);
		render_all(&map, &diagnostics);
	}
}
