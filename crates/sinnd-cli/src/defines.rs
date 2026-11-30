//! `-D <name>=<value>` hyper-parameter values (spec §5.4): checked while parsing the command line,
//! parsed into [`Override`]s for elaboration. The value is a SiNND static expression; the whole
//! argument becomes the source `<-D>`, so diagnostics show it.

use crate::usage::command_line_error;
use sinnd::ast::Ident;
use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::Override;
use sinnd::parser::parse_expression;
use sinnd::source::{SourceMap, Span};

/// Checks a `-D name=value` argument; a syntax error of the value is rendered as diagnostic. The
/// error is the whole text for stderr.
///
/// @param[in] app - name of the app in messages
/// @param[in] define - argument as given
pub fn check_define(app: &str, define: &str) -> Result<(), String> {
	let Some((name, _)) = define.split_once('=') else {
		return Err(command_line_error(app, format!("`-D {define}` needs the form `name=value`")));
	};
	if !is_identifier(name) {
		return Err(command_line_error(app, format!("`{name}` in `-D {define}` is no name")));
	}
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	if parse_define(define, &mut map, &mut diagnostics).is_none() || diagnostics.has_errors() {
		let mut message = render_all(&map, &diagnostics);
		message.push_str(&command_line_error(app, format!("invalid value in `-D {define}`")));
		return Err(message);
	}
	Ok(())
}

/// Returns `true` for an identifier of spec §3.3 (keywords are reported by elaboration as unknown
/// hyper-parameters).
fn is_identifier(name: &str) -> bool {
	let mut chars = name.chars();
	chars.next().is_some_and(|first| first.is_alphabetic() || first == '_')
		&& chars.all(|ch| ch.is_alphanumeric() || ch == '_')
}

/// Parses a `-D name=value` argument that [`check_define`] accepted, adding it to `map` as the
/// source `<-D>`.
///
/// @param[in] define - argument as given
/// @param[in,out] map - receives the source of the argument
/// @param[in,out] diagnostics - receives syntax errors of the value
pub fn parse_define(
	define: &str,
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Option<Override> {
	let length = define.find('=')?;
	let source = map.add("<-D>", define);
	let name = Ident { name: define[..length].to_owned(), span: Span::new(source, 0, length) };
	let value = parse_expression(source, map.text(source), length + 1, diagnostics)?;
	Some(Override { name, value })
}

/// Parses all `-D` arguments, which [`check_define`] accepted.
///
/// @param[in] defines - arguments as given
/// @param[in,out] map - receives their sources
/// @param[in,out] diagnostics - receives syntax errors of the values
pub fn parse_defines(
	defines: &[String],
	map: &mut SourceMap,
	diagnostics: &mut Diagnostics,
) -> Vec<Override> {
	defines.iter().filter_map(|define| parse_define(define, map, diagnostics)).collect()
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn identifiers_3_3() {
		assert!(is_identifier("_x1"));
		assert!(is_identifier("αβ"));
		assert!(!is_identifier(""));
		assert!(!is_identifier("1x"));
		assert!(!is_identifier("a-b"));
	}

	#[test]
	fn checks_defines() {
		assert!(check_define("app", "n=2").is_ok());
		assert!(check_define("app", "n").unwrap_err().contains("needs the form `name=value`"));
		assert!(check_define("app", "2n=1").unwrap_err().contains("is no name"));
		let message = check_define("app", "n=(1").unwrap_err();
		assert!(message.starts_with("<-D>:1:"), "{message}");
		assert!(message.contains("app: error: invalid value in `-D n=(1`"));
	}

	#[test]
	fn parses_defines() {
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let overrides =
			parse_defines(&["n=2".to_owned(), "s=[1, 2]".to_owned()], &mut map, &mut diagnostics);
		assert!(!diagnostics.has_errors());
		let names: Vec<_> = overrides.iter().map(|o| o.name.name.as_str()).collect();
		assert_eq!(names, ["n", "s"]);
	}
}
