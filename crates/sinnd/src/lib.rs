//! SiNND language library: lexer, parser, AST, formatter, modules, static semantics, static
//! evaluation, shapes, elaboration, graph IR, graph rewriting, definition view, exporter support
//! and diagnostics (spec `doc/sinnd-spec.md`).

#![forbid(unsafe_code)]

pub mod ast;
pub mod diag;
pub mod elaborate;
pub mod format;
pub mod graph;
pub mod highlight;
pub mod interop;
pub mod lexer;
pub mod modules;
pub mod parser;
pub mod rearrange;
pub mod rewrite;
pub mod semantics;
pub mod shapes;
pub mod solve;
pub mod sort;
pub mod source;
pub mod statics;
pub mod text;
pub mod token;
pub mod view;

#[cfg(test)]
mod testing;
