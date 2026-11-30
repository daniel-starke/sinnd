//! The chart annotations of spec §13 (`@label`, `@note`, `@color`, `@collapsed`, `@expanded`,
//! `@unroll`, `@hidden`), read from evaluated graph IR annotations or from the AST. Other
//! annotations are ignored; so are chart annotations with arguments of the wrong kind.

use super::Item;
use sinnd::ast;
use sinnd::graph;
use sinnd::statics::Value;

/// The chart annotations of an item.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Style {
	pub label: Option<String>,
	pub note: Option<String>,
	pub color: Option<String>,
	/// `Some(true)` for `@collapsed`, `Some(false)` for `@expanded`.
	pub collapsed: Option<bool>,
	pub unroll: bool,
	pub hidden: bool,
}

impl Style {
	fn apply(&mut self, name: &str, text: Option<String>) {
		match name {
			"label" => self.label = text.or(self.label.take()),
			"note" => self.note = text.or(self.note.take()),
			"color" => self.color = text.or(self.color.take()),
			"collapsed" => self.collapsed = Some(true),
			"expanded" => self.collapsed = Some(false),
			"unroll" => self.unroll = true,
			"hidden" => self.hidden = true,
			_ => {}
		}
	}

	/// The style of evaluated annotations; later annotations win.
	pub fn from_graph(annotations: &[graph::Annotation]) -> Style {
		let mut style = Style::default();
		for annotation in annotations {
			let text = match annotation.args.first() {
				Some((_, Value::Str(text))) => Some(text.clone()),
				_ => None,
			};
			style.apply(&annotation.name, text);
		}
		style
	}

	/// The style of AST annotations; only string literal arguments count.
	pub fn from_ast(annotations: &[ast::Annotation]) -> Style {
		let mut style = Style::default();
		for annotation in annotations {
			let text = annotation.args.as_ref().and_then(|args| match args.items.first() {
				Some(ast::Arg::Positional(ast::Expr {
					kind: ast::ExprKind::Str(literal), ..
				})) => Some(literal.value.clone()),
				_ => None,
			});
			style.apply(&annotation.name.name, text);
		}
		style
	}

	/// `self` with the unset parts taken from `fallback` (statement over definition annotations).
	pub fn or(self, fallback: &Style) -> Style {
		Style {
			label: self.label.or_else(|| fallback.label.clone()),
			note: self.note.or_else(|| fallback.note.clone()),
			color: self.color.or_else(|| fallback.color.clone()),
			collapsed: self.collapsed.or(fallback.collapsed),
			unroll: self.unroll || fallback.unroll,
			hidden: self.hidden || fallback.hidden,
		}
	}

	/// Puts label, note and color on an item; a replaced label moves to the subtitle.
	pub(crate) fn decorate(&self, item: &mut Item) {
		if let Some(label) = &self.label {
			let original = std::mem::replace(&mut item.label, label.clone());
			if item.subtitle.is_none() && !original.is_empty() && original != *label {
				item.subtitle = Some(original);
			}
		}
		if self.note.is_some() {
			item.note.clone_from(&self.note);
		}
		if self.color.is_some() {
			item.color.clone_from(&self.color);
		}
	}
}
