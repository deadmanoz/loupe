//! Backend that shells out to the Kimi Code CLI.
//!
//! Kimi is verifier-only for now. Discovery remains Claude-only because
//! discovery fans out one agent per source file and relies on
//! `submit_finding`; Kimi's MCP submission path is first proven here for
//! verifier verdicts.
//!
//! Wire shape: `kimi --yolo -p "$prompt" --output-format text`.
//! `--yolo` is acceptable here for the same reason Claude and Codex
//! run with their approval bypass flags: the bubblewrap sandbox is the
//! security boundary, and the verifier must be able to call MCP tools
//! from a non-interactive prompt-mode session.

use std::path::{Path, PathBuf};
use std::process::Stdio;

use anyhow::{anyhow, Context, Result};
use async_trait::async_trait;
use tokio::io::AsyncReadExt;
use tokio::time::timeout;

use super::mcp::{bind_mcp_into_sandbox, mcp_command_paths, mcp_serve_args, McpContext};
use super::{
	env_value, home_path, summarize_cli_stream_for_error, CliModelConfig, LlmBackend, LlmRequest,
	LlmResponse,
};
use crate::sandbox::SandboxBuilder;

const BACKEND_ID: &str = "kimi-cli";
const KIMI_BIN: &str = "kimi";
pub const DEFAULT_KIMI_MODEL: &str = "kimi-for-coding";
pub const DEFAULT_KIMI_EFFORT: &str = "xhigh";
const MAX_CLI_DIAGNOSTIC_CHARS: usize = 2_000;
const SANDBOX_KIMI_HOME: &str = "/home/scanner/.kimi-code";
const SANDBOX_KIMI_MCP_CONFIG: &str = "/home/scanner/.kimi-code/mcp.json";
const SANDBOX_KIMI_CWD: &str = "/home/scanner";

struct McpScratch {
	#[allow(dead_code)] // RAII: keep the tempdir alive for the subprocess.
	dir: tempfile::TempDir,
	config_path: PathBuf,
}

fn prepare_mcp_scratch(
	ctx: &McpContext, repo_id: i64, job_id: Option<i64>, finding_id: Option<i64>,
	sandbox_workdir: &str, disable_sandbox: bool,
) -> Result<McpScratch> {
	let dir = tempfile::Builder::new()
		.prefix("loupe-kimi-mcp-")
		.tempdir()
		.context("creating Kimi MCP scratch tempdir")?;
	let config_path = dir.path().join("mcp.json");
	let args = mcp_serve_args(ctx, repo_id, job_id, finding_id, sandbox_workdir, disable_sandbox);
	let (loupe_cmd, bkb_cmd) = mcp_command_paths(ctx, disable_sandbox);
	let mut servers = serde_json::Map::new();
	servers.insert(
		"loupe".to_string(),
		serde_json::json!({
			"type": "stdio",
			"command": loupe_cmd,
			"args": args,
			"env": {}
		}),
	);
	if let Some(bkb_cmd) = bkb_cmd {
		servers.insert(
			"bkb".to_string(),
			serde_json::json!({
				"type": "stdio",
				"command": bkb_cmd,
				"args": [],
				"env": { "BKB_API_URL": ctx.bkb_api_url.as_str() }
			}),
		);
	}
	let config = serde_json::json!({ "mcpServers": servers });
	std::fs::write(&config_path, serde_json::to_vec_pretty(&config)?)
		.with_context(|| format!("writing Kimi MCP config at {}", config_path.display()))?;
	Ok(McpScratch { dir, config_path })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KimiAuthMode {
	ConfigLogin,
	EnvProvider,
}

pub struct KimiCliBackend {
	bin: String,
	agent: CliModelConfig,
	mcp: Option<McpContext>,
	log_agent_output: bool,
	#[cfg(test)]
	disable_sandbox: bool,
}

impl KimiCliBackend {
	pub fn new() -> Self {
		Self {
			bin: KIMI_BIN.to_owned(),
			agent: CliModelConfig {
				model: DEFAULT_KIMI_MODEL.to_owned(),
				effort: DEFAULT_KIMI_EFFORT.to_owned(),
			},
			mcp: None,
			log_agent_output: false,
			#[cfg(test)]
			disable_sandbox: false,
		}
	}

	pub fn with_bin(bin: impl Into<String>) -> Self {
		Self { bin: bin.into(), ..Self::new() }
	}

	pub fn with_agent_config(mut self, agent: CliModelConfig) -> Self {
		self.agent = agent;
		self
	}

	pub fn with_log_agent_output(mut self, enabled: bool) -> Self {
		self.log_agent_output = enabled;
		self
	}

	pub fn with_mcp_context(mut self, mcp: McpContext) -> Self {
		self.mcp = Some(mcp);
		self
	}

	#[cfg(test)]
	fn with_sandbox_disabled_for_tests(mut self) -> Self {
		self.disable_sandbox = true;
		self
	}
}

impl Default for KimiCliBackend {
	fn default() -> Self {
		Self::new()
	}
}

#[async_trait]
impl LlmBackend for KimiCliBackend {
	fn id(&self) -> &'static str {
		BACKEND_ID
	}

	async fn run(&self, req: LlmRequest) -> Result<LlmResponse> {
		tracing::debug!(
			backend = BACKEND_ID,
			workdir = %req.workdir.display(),
			model = %self.agent.model,
			effort = %self.agent.effort,
			prompt_chars = req.prompt.chars().count(),
			timeout_ms = req.timeout.as_millis() as u64,
			"kimi-cli: invoking",
		);
		let started = std::time::Instant::now();
		let auth_mode = if kimi_model_api_key_env().is_some() {
			KimiAuthMode::EnvProvider
		} else {
			KimiAuthMode::ConfigLogin
		};

		#[cfg(test)]
		let sandbox_builder = if self.disable_sandbox {
			SandboxBuilder::disabled_for_tests(&req.workdir)
		} else {
			SandboxBuilder::new(&req.workdir)
		};
		#[cfg(not(test))]
		let sandbox_builder = SandboxBuilder::new(&req.workdir);
		#[cfg(test)]
		let disable_sandbox = self.disable_sandbox || crate::sandbox::sandbox_disabled();
		#[cfg(not(test))]
		let disable_sandbox = crate::sandbox::sandbox_disabled();

		let mut sandbox = sandbox_builder
			.allow_network()
			.chdir(SANDBOX_KIMI_CWD)
			.allow_binary(&self.bin)
			.with_context(|| format!("preparing sandbox for `{}`", self.bin))?
			.set_env("KIMI_CODE_HOME", SANDBOX_KIMI_HOME)
			.set_env("KIMI_DISABLE_TELEMETRY", "1")
			.set_env("KIMI_CODE_NO_AUTO_UPDATE", "1")
			.set_env("KIMI_CODE_BACKGROUND_KEEP_ALIVE_ON_EXIT", "0")
			.forward_env("KIMI_MODEL_API_KEY")
			.forward_env("KIMI_MODEL_PROVIDER_TYPE")
			.forward_env("KIMI_MODEL_BASE_URL")
			.forward_env("KIMI_MODEL_MAX_CONTEXT_SIZE")
			.forward_env("KIMI_MODEL_CAPABILITIES")
			.forward_env("KIMI_MODEL_THINKING_MODE")
			.forward_env("KIMI_MODEL_ADAPTIVE_THINKING")
			.forward_env("HTTPS_PROXY")
			.forward_env("HTTP_PROXY")
			.forward_env("ALL_PROXY")
			.forward_env("NO_PROXY");
		if auth_mode == KimiAuthMode::EnvProvider {
			sandbox = sandbox
				.set_env("KIMI_MODEL_NAME", self.agent.model.clone())
				.set_env("KIMI_MODEL_THINKING_EFFORT", self.agent.effort.clone());
		}
		let operator_kimi_dir = kimi_home_dir();
		if let Some(kimi_dir) = &operator_kimi_dir {
			sandbox = sandbox
				.bind_ro(kimi_dir.join("config.toml"), format!("{SANDBOX_KIMI_HOME}/config.toml"))
				.bind_ro(kimi_dir.join("credentials"), format!("{SANDBOX_KIMI_HOME}/credentials"));
		}

		let _mcp_scratch = match (&self.mcp, req.repo_id) {
			(Some(ctx), Some(repo_id)) => {
				let sandbox_workdir = if disable_sandbox {
					req.workdir.to_string_lossy().into_owned()
				} else {
					"/workdir".to_owned()
				};
				let scratch = prepare_mcp_scratch(
					ctx,
					repo_id,
					req.job_id,
					req.finding_id,
					&sandbox_workdir,
					disable_sandbox,
				)
				.context("preparing Kimi MCP scratch directory")?;
				if disable_sandbox {
					if let Some(kimi_dir) = &operator_kimi_dir {
						copy_kimi_auth_into_scratch(kimi_dir, scratch.dir.path())
							.context("copying Kimi auth into MCP scratch directory")?;
					}
					sandbox = sandbox.set_env("KIMI_CODE_HOME", scratch.dir.path().as_os_str());
				} else {
					sandbox = bind_mcp_into_sandbox(sandbox, ctx)
						.bind_ro(scratch.config_path.clone(), SANDBOX_KIMI_MCP_CONFIG);
				}
				Some(scratch)
			},
			(Some(_), None) => {
				tracing::debug!(
					backend = BACKEND_ID,
					"MCP context configured but request has no repo_id; skipping Kimi MCP config",
				);
				None
			},
			_ => None,
		};

		let mut cmd = sandbox.build(&self.bin);
		for arg in kimi_invocation_args(&self.agent, auth_mode, &req.prompt) {
			cmd.arg(arg);
		}
		cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
		cmd.kill_on_drop(true);

		let mut child = cmd
			.spawn()
			.with_context(|| format!("spawning `{}` (is Kimi CLI installed?)", self.bin))?;
		let stdout_handle = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
		let stderr_handle = child.stderr.take().ok_or_else(|| anyhow!("no stderr"))?;

		let cancel = req.cancel.clone();
		let wait_fut = async move {
			tokio::select! {
				biased;
				_ = cancel.cancelled() => {
					let _ = child.kill().await;
					Err(anyhow!("cancelled"))
				}
				res = child.wait() => res.map_err(Into::into),
			}
		};

		let (status, stdout, stderr) = match timeout(req.timeout, async {
			let mut stdout_buf = Vec::new();
			let mut stderr_buf = Vec::new();
			let mut so = stdout_handle;
			let mut se = stderr_handle;
			let (status, _, _) = tokio::join!(
				wait_fut,
				so.read_to_end(&mut stdout_buf),
				se.read_to_end(&mut stderr_buf),
			);
			Result::<_>::Ok((status?, stdout_buf, stderr_buf))
		})
		.await
		{
			Ok(inner) => inner?,
			Err(_) => return Err(anyhow!("kimi CLI timed out after {:?}", req.timeout)),
		};

		if !status.success() {
			let stderr_text = String::from_utf8_lossy(&stderr);
			let stdout_text = String::from_utf8_lossy(&stdout);
			let combined = format!(
				"stderr(chars={})=`{}` stdout(chars={})=`{}`",
				stderr_text.chars().count(),
				summarize_cli_stream_for_error(&stderr_text, MAX_CLI_DIAGNOSTIC_CHARS),
				stdout_text.chars().count(),
				summarize_cli_stream_for_error(&stdout_text, MAX_CLI_DIAGNOSTIC_CHARS),
			);
			return Err(anyhow!("kimi CLI exited with {}: {}", status, combined));
		}

		let text =
			String::from_utf8(stdout).map_err(|e| anyhow!("kimi CLI stdout was not UTF-8: {e}"))?;
		if self.log_agent_output {
			tracing::info!(
				backend = BACKEND_ID,
				agent_stdout = %text,
				"kimi-cli: agent stdout (full)"
			);
			if !stderr.is_empty() {
				let stderr_text = String::from_utf8_lossy(&stderr);
				tracing::info!(
					backend = BACKEND_ID,
					agent_stderr = %stderr_text,
					"kimi-cli: agent stderr (full)"
				);
			}
		}
		tracing::debug!(
			backend = BACKEND_ID,
			elapsed_ms = started.elapsed().as_millis() as u64,
			stdout_chars = text.chars().count(),
			stderr_chars = stderr.len(),
			"kimi-cli: subprocess succeeded",
		);
		Ok(LlmResponse { text, backend_id: BACKEND_ID })
	}
}

fn copy_kimi_auth_into_scratch(kimi_dir: &Path, scratch_home: &Path) -> Result<()> {
	copy_file_if_exists(&kimi_dir.join("config.toml"), &scratch_home.join("config.toml"))?;
	let credentials = kimi_dir.join("credentials");
	let scratch_credentials = scratch_home.join("credentials");
	if credentials.is_file() {
		copy_file_if_exists(&credentials, &scratch_credentials)?;
	} else if credentials.is_dir() {
		std::fs::create_dir_all(&scratch_credentials).with_context(|| {
			format!("creating Kimi credentials scratch dir {}", scratch_credentials.display())
		})?;
		for entry in std::fs::read_dir(&credentials)
			.with_context(|| format!("reading Kimi credentials dir {}", credentials.display()))?
		{
			let entry = entry?;
			if entry.file_type().map(|t| t.is_file()).unwrap_or(false) {
				copy_file_if_exists(&entry.path(), &scratch_credentials.join(entry.file_name()))?;
			}
		}
	}
	Ok(())
}

fn copy_file_if_exists(src: &Path, dst: &Path) -> Result<()> {
	if src.is_file() {
		std::fs::copy(src, dst)
			.with_context(|| format!("copying {} to {}", src.display(), dst.display()))?;
	}
	Ok(())
}

fn kimi_invocation_args(
	agent: &CliModelConfig, auth_mode: KimiAuthMode, prompt: &str,
) -> Vec<String> {
	let mut args = Vec::new();
	args.push("--yolo".to_owned());
	if auth_mode == KimiAuthMode::ConfigLogin {
		args.push("-m".to_owned());
		args.push(agent.model.clone());
	}
	args.push("-p".to_owned());
	args.push(prompt.to_owned());
	args.push("--output-format".to_owned());
	args.push("text".to_owned());
	args
}

pub fn kimi_available() -> bool {
	kimi_available_bin(KIMI_BIN)
}

fn kimi_available_bin(bin: &str) -> bool {
	std::process::Command::new(bin)
		.arg("--version")
		.stdout(Stdio::null())
		.stderr(Stdio::null())
		.status()
		.map(|s| s.success())
		.unwrap_or(false)
}

pub fn kimi_compatible() -> bool {
	kimi_compatible_bin(KIMI_BIN)
}

fn kimi_compatible_bin(bin: &str) -> bool {
	let output = std::process::Command::new(bin).arg("--help").output();
	let Ok(output) = output else {
		return false;
	};
	if !output.status.success() {
		return false;
	}
	let help = String::from_utf8_lossy(&output.stdout);
	help.contains("--prompt")
		&& help.contains("--output-format")
		&& help.contains("--yolo")
		&& (help.contains("--model") || help.contains("-m,"))
}

pub fn kimi_home_dir() -> Option<PathBuf> {
	if let Some(home) = std::env::var_os("KIMI_CODE_HOME").filter(|v| !v.is_empty()) {
		return Some(PathBuf::from(home));
	}
	home_path(".kimi-code")
}

pub(crate) fn kimi_model_api_key_env() -> Option<std::ffi::OsString> {
	env_value("KIMI_MODEL_API_KEY")
}

pub fn kimi_auth_available() -> bool {
	kimi_model_api_key_env().is_some() || kimi_home_dir().is_some_and(|p| kimi_home_has_auth(&p))
}

pub fn kimi_ready() -> bool {
	kimi_available() && kimi_compatible() && kimi_auth_available()
}

fn kimi_home_has_auth(home: &Path) -> bool {
	dir_has_any_file(&home.join("credentials"))
		|| config_has_provider_api_key(&home.join("config.toml"))
}

fn dir_has_any_file(path: &Path) -> bool {
	let Ok(mut entries) = std::fs::read_dir(path) else {
		return false;
	};
	entries.any(|entry| entry.map(|e| e.path().is_file()).unwrap_or(false))
}

fn config_has_provider_api_key(path: &Path) -> bool {
	let Ok(raw) = std::fs::read_to_string(path) else {
		return false;
	};
	let Ok(value) = raw.parse::<toml::Value>() else {
		return false;
	};
	let Some(providers) = value.get("providers").and_then(|v| v.as_table()) else {
		return false;
	};
	providers.values().any(|provider| {
		provider.get("api_key").and_then(|v| v.as_str()).is_some_and(|v| !v.trim().is_empty())
	})
}

#[cfg(test)]
mod tests {
	use std::ffi::{OsStr, OsString};
	use std::path::Path;
	use std::time::Duration;

	use tokio::sync::Mutex;
	use tokio_util::sync::CancellationToken;

	use super::*;

	static ENV_LOCK: Mutex<()> = Mutex::const_new(());

	struct EnvGuard {
		name: &'static str,
		old: Option<OsString>,
	}

	impl EnvGuard {
		fn set(name: &'static str, value: impl AsRef<OsStr>) -> Self {
			let old = std::env::var_os(name);
			std::env::set_var(name, value);
			Self { name, old }
		}

		fn unset(name: &'static str) -> Self {
			let old = std::env::var_os(name);
			std::env::remove_var(name);
			Self { name, old }
		}
	}

	impl Drop for EnvGuard {
		fn drop(&mut self) {
			if let Some(old) = &self.old {
				std::env::set_var(self.name, old);
			} else {
				std::env::remove_var(self.name);
			}
		}
	}

	#[cfg(unix)]
	fn sh_single_quote(path: &Path) -> String {
		format!("'{}'", path.to_string_lossy().replace('\'', "'\\''"))
	}

	#[test]
	fn invocation_args_select_model_only_in_config_mode() {
		let agent = CliModelConfig { model: "kimi-custom".into(), effort: "xhigh".into() };
		let config_args = kimi_invocation_args(&agent, KimiAuthMode::ConfigLogin, "hello");
		assert!(config_args.iter().any(|arg| arg == "--yolo"));
		assert!(config_args.windows(2).any(|w| w == ["-m", "kimi-custom"]));
		assert!(config_args.windows(2).any(|w| w == ["-p", "hello"]));
		assert!(config_args.windows(2).any(|w| w == ["--output-format", "text"]));

		let env_args = kimi_invocation_args(&agent, KimiAuthMode::EnvProvider, "hello");
		assert!(!env_args.iter().any(|arg| arg == "-m"));
		assert!(env_args.windows(2).any(|w| w == ["-p", "hello"]));
	}

	#[test]
	fn compatibility_requires_prompt_output_and_model_flags() {
		let dir = tempfile::tempdir().unwrap();
		let ok = dir.path().join("kimi-ok");
		let bad = dir.path().join("kimi-bad");
		write_fake_help(
			&ok,
			"Usage\n  -y, --yolo\n  -m, --model <model>\n  -p, --prompt <prompt>\n  --output-format <format>\n",
		);
		write_fake_help(&bad, "Usage\n  -p, --prompt <prompt>\n");
		assert!(kimi_compatible_bin(ok.to_str().unwrap()));
		assert!(!kimi_compatible_bin(bad.to_str().unwrap()));
	}

	#[test]
	fn auth_accepts_env_or_provider_api_key_but_not_config_only() {
		let dir = tempfile::tempdir().unwrap();
		std::fs::write(dir.path().join("config.toml"), "default_model = \"kimi\"\n").unwrap();
		assert!(!kimi_home_has_auth(dir.path()));
		std::fs::write(
			dir.path().join("config.toml"),
			"[providers.kimi]\ntype = \"openai-compatible\"\napi_key = \"secret\"\n",
		)
		.unwrap();
		assert!(kimi_home_has_auth(dir.path()));
	}

	#[cfg(unix)]
	fn write_fake_help(path: &Path, help: &str) {
		use std::os::unix::fs::PermissionsExt;
		std::fs::write(
			path,
			format!(
				"#!/bin/sh\nif [ \"$1\" = \"--help\" ]; then cat <<'EOF'\n{help}EOF\nexit 0\nfi\nexit 0\n"
			),
		)
		.unwrap();
		std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
	}

	#[cfg(unix)]
	fn write_sleeping_fake_cli(bin_path: &Path, pid_path: &Path) {
		use std::os::unix::fs::PermissionsExt;
		std::fs::write(
			bin_path,
			format!("#!/bin/sh\necho $$ > {}\nexec sleep 30\n", sh_single_quote(pid_path)),
		)
		.unwrap();
		std::fs::set_permissions(bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
	}

	#[cfg(unix)]
	fn write_env_recording_fake_cli(
		bin_path: &Path, args_path: &Path, model_path: &Path, effort_path: &Path,
	) {
		use std::os::unix::fs::PermissionsExt;
		std::fs::write(
			bin_path,
			format!(
				"#!/bin/sh\nprintf '%s\\n' \"$@\" > {}\nprintf '%s\\n' \"$KIMI_MODEL_NAME\" > {}\nprintf '%s\\n' \"$KIMI_MODEL_THINKING_EFFORT\" > {}\nprintf 'ok\\n'\n",
				sh_single_quote(args_path),
				sh_single_quote(model_path),
				sh_single_quote(effort_path),
			),
		)
		.unwrap();
		std::fs::set_permissions(bin_path, std::fs::Permissions::from_mode(0o755)).unwrap();
	}

	#[cfg(unix)]
	async fn wait_for_pid_file(pid_path: &Path, deadline: Duration) -> bool {
		let started = std::time::Instant::now();
		while started.elapsed() < deadline {
			if pid_path.exists() {
				return true;
			}
			tokio::time::sleep(Duration::from_millis(10)).await;
		}
		false
	}

	#[cfg(unix)]
	#[tokio::test]
	async fn env_provider_sets_model_from_agent_config_without_model_arg() {
		let _guard = ENV_LOCK.lock().await;
		let _api_key = EnvGuard::set("KIMI_MODEL_API_KEY", "test-key");
		let _model_name = EnvGuard::unset("KIMI_MODEL_NAME");
		let workdir = tempfile::tempdir().unwrap();
		let scratch = tempfile::tempdir().unwrap();
		let bin_path = scratch.path().join("fake-kimi");
		let args_path = scratch.path().join("args");
		let model_path = scratch.path().join("model");
		let effort_path = scratch.path().join("effort");
		write_env_recording_fake_cli(&bin_path, &args_path, &model_path, &effort_path);

		let backend = KimiCliBackend::with_bin(bin_path.to_string_lossy())
			.with_agent_config(CliModelConfig {
				model: "kimi-configured".to_owned(),
				effort: "high".to_owned(),
			})
			.with_sandbox_disabled_for_tests();
		let req = LlmRequest {
			prompt: "verify this".into(),
			workdir: workdir.path().to_path_buf(),
			timeout: Duration::from_secs(5),
			cancel: CancellationToken::new(),
			repo_id: None,
			job_id: None,
			finding_id: None,
		};

		let resp = backend.run(req).await.expect("fake kimi succeeds");

		assert_eq!(resp.backend_id, BACKEND_ID);
		assert_eq!(resp.text, "ok\n");
		let args = std::fs::read_to_string(args_path).unwrap();
		assert!(!args.lines().any(|arg| arg == "-m"), "args: {args}");
		assert!(args.lines().any(|arg| arg == "-p"), "args: {args}");
		assert_eq!(std::fs::read_to_string(model_path).unwrap().trim(), "kimi-configured");
		assert_eq!(std::fs::read_to_string(effort_path).unwrap().trim(), "high");
	}

	#[cfg(unix)]
	#[tokio::test]
	async fn timeout_kills_subprocess() {
		let _guard = ENV_LOCK.lock().await;
		let _api_key = EnvGuard::unset("KIMI_MODEL_API_KEY");
		let workdir = tempfile::tempdir().unwrap();
		let scratch = tempfile::tempdir().unwrap();
		let bin_path = scratch.path().join("fake-kimi");
		let pid_path = scratch.path().join("pid");
		write_sleeping_fake_cli(&bin_path, &pid_path);

		let backend =
			KimiCliBackend::with_bin(bin_path.to_string_lossy()).with_sandbox_disabled_for_tests();
		let req = LlmRequest {
			prompt: "irrelevant".into(),
			workdir: workdir.path().to_path_buf(),
			timeout: Duration::from_secs(8),
			cancel: CancellationToken::new(),
			repo_id: None,
			job_id: None,
			finding_id: None,
		};
		let run = tokio::spawn(async move { backend.run(req).await });
		assert!(wait_for_pid_file(&pid_path, Duration::from_secs(5)).await);
		let err = run.await.unwrap().expect_err("must time out");
		assert!(err.to_string().contains("timed out"), "unexpected error: {err}");
	}
}
