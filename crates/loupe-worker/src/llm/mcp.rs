//! Shared MCP-attachment plumbing for both LLM backends.
//!
//! Both `claude` and `codex` need to advertise the same loupe MCP
//! server (and optionally bkb-mcp) to the agent at invocation time.
//! The sandbox-side paths are identical across backends — only the
//! mechanism for *telling the CLI to load the config* differs:
//!
//! - claude takes `--mcp-config <file>` pointing at a JSON file the
//!   per-call scratch dir holds.
//! - codex takes `-c mcp_servers.<name>.command="..."` repeated for
//!   each TOML key under `mcp_servers.<name>`; no scratch file.
//!
//! Each backend wraps the same args list (this module's
//! [`mcp_serve_args`]) into its CLI's preferred shape. The sandbox
//! bind-mounts and cert paths are identical, so [`bind_mcp_into_sandbox`]
//! does that work in one place.

use std::path::PathBuf;

use crate::sandbox::SandboxBuilder;

/// Fixed sandbox paths the MCP child resolves at runtime. Inside the
/// bwrap sandbox the agent only ever sees these, regardless of
/// where the host install actually lives — the bind mounts in
/// [`bind_mcp_into_sandbox`] keep the abstraction watertight.
pub const SANDBOX_LOUPE_BIN: &str = "/loupe/loupe-worker";
pub const SANDBOX_CA_CERT: &str = "/loupe/ca.pem";
pub const SANDBOX_CLIENT_CERT: &str = "/loupe/worker.pem";
pub const SANDBOX_CLIENT_KEY: &str = "/loupe/worker.key";
pub const SANDBOX_BKB_MCP_BIN: &str = "/loupe/bkb-mcp";

/// Default BKB HTTP API endpoint for the bkb-mcp child.
///
/// bkb-mcp's own compiled-in default (`http://127.0.0.1:3000`) is
/// handy for a developer running the BKB stack locally but useless
/// on a fresh worker host that has only `cargo install`'d the
/// client. Loupe overrides unconditionally so the bkb tools work
/// out of the box pointing at the public hosted instance, with
/// uniform behaviour across the worker fleet.
///
/// Operators with a self-hosted BKB instance can override this through
/// the worker config.
pub const DEFAULT_BKB_API_URL: &str = "https://bitcoinknowledge.dev";

/// Everything the MCP child needs to talk back to loupe-server.
/// Built once at worker startup from the `loupe-worker run` CLI
/// flags and stashed on the backend; per-call data (the repo id /
/// job id) arrives through [`super::LlmRequest`].
#[derive(Debug, Clone)]
pub struct McpContext {
	/// Path to the loupe-worker binary on the host. Usually
	/// `std::env::current_exe()` for the worker itself, so the same
	/// binary serves both `run` and `mcp-serve` modes.
	pub worker_binary: PathBuf,
	/// loupe-server URL the MCP child will call back to.
	pub server_url: String,
	pub tls: McpTlsSource,
	/// Optional `bkb-mcp` binary path. When `Some`, the per-call MCP
	/// config gets a second server entry exposing bkb's spec /
	/// historical-context tools (`bkb_search`, `bkb_lookup_bip`, …)
	/// alongside loupe's `submit_finding`. None means "host doesn't
	/// have bkb-mcp installed; advertise loupe only."
	pub bkb_mcp_path: Option<PathBuf>,
	/// HTTP API endpoint for the optional bkb-mcp child.
	pub bkb_api_url: String,
}

#[derive(Debug, Clone)]
pub enum McpTlsSource {
	Paths { ca_cert_path: PathBuf, client_cert_path: PathBuf, client_key_path: PathBuf },
	Env,
}

/// Resolve the MCP child command paths for the caller's filesystem
/// view. Inside bwrap the binaries are mounted at stable `/loupe/...`
/// paths. With `LOUPE_DISABLE_SANDBOX`, there is no mount namespace,
/// so the agent must spawn the real host paths from [`McpContext`].
pub fn mcp_command_paths(ctx: &McpContext, disable_sandbox: bool) -> (String, Option<String>) {
	if disable_sandbox {
		(
			ctx.worker_binary.to_string_lossy().into_owned(),
			ctx.bkb_mcp_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
		)
	} else {
		(
			SANDBOX_LOUPE_BIN.to_owned(),
			ctx.bkb_mcp_path.as_ref().map(|_| SANDBOX_BKB_MCP_BIN.to_owned()),
		)
	}
}

/// Build the args list that gets appended to `loupe-worker
/// mcp-serve` for one MCP-attached agent invocation. In sandboxed
/// mode, cert paths use the fixed bind mounts above; in disabled
/// sandbox mode, they use the real host paths from [`McpContext`].
/// Per-call data (`repo_id`, `job_id`, `finding_id`,
/// `sandbox_workdir`) is wired by the caller.
///
/// `job_id` is optional — the MCP server hides `submit_finding` when
/// it isn't supplied (e.g. a future read-only diagnostic flow).
/// `finding_id`, when present, flips the MCP server into verify
/// mode: it advertises `submit_verdict` / `submit_patch` /
/// `validate_patch` instead of `submit_finding` / `validate_poc`.
/// Both backends emit the same args list; only the wrapper around
/// it (a JSON file vs. `-c` overrides) differs.
pub fn mcp_serve_args(
	ctx: &McpContext, repo_id: i64, job_id: Option<i64>, finding_id: Option<i64>,
	sandbox_workdir: &str, disable_sandbox: bool,
) -> Vec<String> {
	let mut args: Vec<String> = vec![
		"mcp-serve".into(),
		"--server-url".into(),
		ctx.server_url.clone(),
		"--repo-id".into(),
		repo_id.to_string(),
		"--workdir".into(),
		sandbox_workdir.to_owned(),
	];
	if let McpTlsSource::Paths { ca_cert_path, client_cert_path, client_key_path } = &ctx.tls {
		let (ca, cert, key) = if disable_sandbox {
			(
				ca_cert_path.to_string_lossy().into_owned(),
				client_cert_path.to_string_lossy().into_owned(),
				client_key_path.to_string_lossy().into_owned(),
			)
		} else {
			(
				SANDBOX_CA_CERT.to_owned(),
				SANDBOX_CLIENT_CERT.to_owned(),
				SANDBOX_CLIENT_KEY.to_owned(),
			)
		};
		args.splice(3..3, ["--ca-cert".into(), ca, "--cert".into(), cert, "--key".into(), key]);
	}
	if let Some(j) = job_id {
		args.push("--job-id".into());
		args.push(j.to_string());
	}
	if let Some(f) = finding_id {
		args.push("--finding-id".into());
		args.push(f.to_string());
	}
	args
}

/// Bind the worker binary, mTLS cert/key/CA, and (optionally) the
/// bkb-mcp binary into the sandbox at the fixed paths above. Idempotent
/// across both backends — same mounts, same paths.
pub fn bind_mcp_into_sandbox(sandbox: SandboxBuilder, ctx: &McpContext) -> SandboxBuilder {
	let mut sb = sandbox.bind_ro(ctx.worker_binary.clone(), SANDBOX_LOUPE_BIN);
	match &ctx.tls {
		McpTlsSource::Paths { ca_cert_path, client_cert_path, client_key_path } => {
			sb = sb
				.bind_ro(ca_cert_path.clone(), SANDBOX_CA_CERT)
				.bind_ro(client_cert_path.clone(), SANDBOX_CLIENT_CERT)
				.bind_ro(client_key_path.clone(), SANDBOX_CLIENT_KEY);
		},
		McpTlsSource::Env => {
			sb = sb
				.forward_env("LOUPE_WORKER_CA_CERT_PEM")
				.forward_env("LOUPE_WORKER_CA_CERT_PEM_B64")
				.forward_env("LOUPE_WORKER_CERT_PEM")
				.forward_env("LOUPE_WORKER_CERT_PEM_B64")
				.forward_env("LOUPE_WORKER_KEY_PEM");
			sb = sb.forward_env("LOUPE_WORKER_KEY_PEM_B64");
		},
	}
	if let Some(bkb_path) = &ctx.bkb_mcp_path {
		sb = sb.bind_ro(bkb_path.clone(), SANDBOX_BKB_MCP_BIN);
	}
	sb
}

#[cfg(test)]
mod tests {
	use super::*;

	fn mcp_context() -> McpContext {
		McpContext {
			worker_binary: "/host/bin/loupe-worker".into(),
			server_url: "https://loupe-server:8443".into(),
			tls: McpTlsSource::Paths {
				ca_cert_path: "/host/certs/ca.pem".into(),
				client_cert_path: "/host/certs/worker.pem".into(),
				client_key_path: "/host/certs/worker.key".into(),
			},
			bkb_mcp_path: Some("/host/bin/bkb-mcp".into()),
			bkb_api_url: DEFAULT_BKB_API_URL.into(),
		}
	}

	#[test]
	fn mcp_command_paths_use_sandbox_mounts_when_enabled() {
		let (worker, bkb) = mcp_command_paths(&mcp_context(), false);

		assert_eq!(worker, SANDBOX_LOUPE_BIN);
		assert_eq!(bkb.as_deref(), Some(SANDBOX_BKB_MCP_BIN));
	}

	#[test]
	fn mcp_command_paths_use_host_paths_when_sandbox_disabled() {
		let (worker, bkb) = mcp_command_paths(&mcp_context(), true);

		assert_eq!(worker, "/host/bin/loupe-worker");
		assert_eq!(bkb.as_deref(), Some("/host/bin/bkb-mcp"));
	}

	#[test]
	fn mcp_serve_args_use_sandbox_tls_paths_when_enabled() {
		let args = mcp_serve_args(&mcp_context(), 7, Some(9), Some(11), "/workdir", false);

		assert!(args.windows(2).any(|w| w == ["--ca-cert", SANDBOX_CA_CERT]));
		assert!(args.windows(2).any(|w| w == ["--cert", SANDBOX_CLIENT_CERT]));
		assert!(args.windows(2).any(|w| w == ["--key", SANDBOX_CLIENT_KEY]));
		assert!(args.windows(2).any(|w| w == ["--workdir", "/workdir"]));
	}

	#[test]
	fn mcp_serve_args_use_host_tls_paths_when_sandbox_disabled() {
		let args = mcp_serve_args(&mcp_context(), 7, Some(9), Some(11), "/tmp/repo", true);

		assert!(args.windows(2).any(|w| w == ["--ca-cert", "/host/certs/ca.pem"]));
		assert!(args.windows(2).any(|w| w == ["--cert", "/host/certs/worker.pem"]));
		assert!(args.windows(2).any(|w| w == ["--key", "/host/certs/worker.key"]));
		assert!(args.windows(2).any(|w| w == ["--workdir", "/tmp/repo"]));
	}
}
