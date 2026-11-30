//! Development tasks of the SiNND workspace, run with `cargo xtask <task>`.

#![forbid(unsafe_code)]

mod codec;
mod font;
mod sha256;
mod subset;
mod verify;
mod zip;

use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
usage: cargo xtask <task>

tasks:
  update-font [<zip>]     subset the embedded font -> assets/, font_metrics.rs
                          (<zip>: local copy of the pinned DejaVu release, else downloaded)
  check-codec [<dir>]     .onnx files below <dir> (default: the test models of the local Python
                          onnx package) through the protobuf codec, compared with onnx
  verify-onnx [<dir>]     export test and spec models (default, opset 18, functions) to <dir>
                          (default target/verify-onnx), check them with onnx.checker and
                          onnxruntime and compare the variants";

fn main() -> ExitCode {
	let arguments: Vec<String> = std::env::args().skip(1).collect();
	match arguments.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
		["update-font"] | ["update-font", _] => {
			match font::update_font(arguments.get(1).map(Path::new)) {
				Ok(()) => ExitCode::SUCCESS,
				Err(message) => {
					eprintln!("xtask: {message}");
					ExitCode::FAILURE
				}
			}
		}
		["check-codec"] | ["check-codec", _] => {
			match codec::check_codec(arguments.get(1).map(Path::new)) {
				Ok(()) => ExitCode::SUCCESS,
				Err(message) => {
					eprintln!("xtask: {message}");
					ExitCode::FAILURE
				}
			}
		}
		["verify-onnx"] | ["verify-onnx", _] => {
			match verify::verify_onnx(arguments.get(1).map(Path::new)) {
				Ok(()) => ExitCode::SUCCESS,
				Err(message) => {
					eprintln!("xtask: {message}");
					ExitCode::FAILURE
				}
			}
		}
		["-h"] | ["--help"] => {
			println!("{USAGE}");
			ExitCode::SUCCESS
		}
		_ => {
			eprintln!("{USAGE}");
			ExitCode::from(2)
		}
	}
}
