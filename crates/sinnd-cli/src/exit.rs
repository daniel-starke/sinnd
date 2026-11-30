//! Process exit codes shared by all apps (AGENTS.md, command-line conventions).

/// Exit code of an app run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitCode {
	/// Everything went fine; warnings may have been reported.
	Success = 0,
	/// The input has errors (diagnostics were reported).
	InputErrors = 1,
	/// The command line is invalid.
	CommandLine = 2,
	/// Reading or writing a file failed.
	Io = 3,
}

impl ExitCode {
	/// Returns the numeric process exit code.
	pub fn code(self) -> u8 {
		self as u8
	}
}

impl From<ExitCode> for std::process::ExitCode {
	fn from(exit: ExitCode) -> Self {
		std::process::ExitCode::from(exit.code())
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn codes_are_stable() {
		assert_eq!(ExitCode::Success.code(), 0);
		assert_eq!(ExitCode::InputErrors.code(), 1);
		assert_eq!(ExitCode::CommandLine.code(), 2);
		assert_eq!(ExitCode::Io.code(), 3);
	}
}
