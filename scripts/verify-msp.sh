#!/usr/bin/env bash
set -euo pipefail

# Fork verification & rebase guardrail for MSP internal Ruffle builds.
# Run after every upstream rebase or before publishing internal artifacts:
#   ./scripts/verify-msp.sh
#   ./scripts/verify-msp.sh --skip-wasm   # fast Rust/clippy/test check only

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SKIP_WASM=0
for arg in "$@"; do
  case "$arg" in
    --skip-wasm) SKIP_WASM=1 ;;
    -h|--help)
      echo "Usage: $0 [--skip-wasm]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $arg" >&2
      exit 2
      ;;
  esac
done

# Brotli size ceilings (override via env vars if intentional features are added).
MSP_MAX_BR_BYTES="${MSP_MAX_BR_BYTES:-2411724}"        # 2.30 MiB
MSP_SILENT_MAX_BR_BYTES="${MSP_SILENT_MAX_BR_BYTES:-2306867}" # 2.20 MiB

step() {
  printf '\n==> %s\n' "$1"
}

step "Checking Rust & wasm-bindgen versions against Cargo.toml"
REQUIRED_RUST="$(sed -n 's/^rust-version = "\([^"]*\)".*/\1/p' Cargo.toml | head -n1)"
ACTUAL_RUST="$(rustc --version | awk '{print $2}')"
echo "rustc: $ACTUAL_RUST (workspace requires >= $REQUIRED_RUST)"

REQUIRED_WBG="$(sed -nE 's/^wasm-bindgen[[:space:]]*=[[:space:]]*(\{[[:space:]]*version[[:space:]]*=[[:space:]]*)?"=?([^"]+)".*/\2/p' Cargo.toml | head -n1)"
if [[ "$SKIP_WASM" -eq 0 ]]; then
  if ! command -v wasm-bindgen >/dev/null 2>&1; then
    echo "ERROR: wasm-bindgen-cli ($REQUIRED_WBG) not found on PATH." >&2
    exit 1
  fi
  ACTUAL_WBG="$(wasm-bindgen --version | awk '{print $2}')"
  echo "wasm-bindgen: $ACTUAL_WBG (Cargo.toml expects $REQUIRED_WBG)"
  if [[ -n "$REQUIRED_WBG" && "$ACTUAL_WBG" != "$REQUIRED_WBG" ]]; then
    echo "ERROR: wasm-bindgen version mismatch ($ACTUAL_WBG != $REQUIRED_WBG)." >&2
    echo "Install matching CLI: cargo install wasm-bindgen-cli --version =$REQUIRED_WBG" >&2
    exit 1
  fi
fi

step "Checking rustfmt (edition 2024) on MSP fork crates/modules"
rustfmt --edition 2024 --check \
  core/src/diagnostics.rs \
  render/cpu2d/src/lib.rs \
  web/src/msp.rs

step "Running clippy (-D warnings) across native & WASM feature matrix"
cargo clippy -p ruffle_render_cpu2d --all-targets -- -D warnings
cargo clippy -p ruffle_core --no-default-features -- -D warnings
cargo clippy -p ruffle_render_wgpu -- -D warnings
cargo clippy -p ruffle_web --target wasm32-unknown-unknown --no-default-features --features msp-internal-silent -- -D warnings
cargo clippy -p ruffle_web --target wasm32-unknown-unknown --no-default-features --features msp-internal -- -D warnings
cargo clippy -p ruffle_web --target wasm32-unknown-unknown --no-default-features --features msp-internal,diagnostics -- -D warnings
cargo clippy -p ruffle_web --target wasm32-unknown-unknown -- -D warnings

step "Running Rust unit & conformance tests"
cargo test -p ruffle_render_cpu2d
cargo test -p ruffle_core --lib
cargo test -p ruffle_core --no-default-features --lib
cargo test -p tests --test tests -- edittext_autosize_render

if [[ "$SKIP_WASM" -eq 1 ]]; then
  echo ""
  echo "Skipped WASM build/size/JS checks (--skip-wasm)."
  exit 0
fi

step "Building slim MSP internal WASM bundles"
(cd web && npm run build --workspace=ruffle-msp-internal)

step "Running web unit tests, type checks, and eslint"
(
  cd web
  npm test
  npm run checkTypes --workspace=ruffle-msp-internal
  npx eslint packages/msp-internal
)

step "Verifying WASM exports and Brotli size ceilings"
MSP_MAX_BR_BYTES="$MSP_MAX_BR_BYTES" \
MSP_SILENT_MAX_BR_BYTES="$MSP_SILENT_MAX_BR_BYTES" \
node --input-type=module - <<'EOF'
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { execFileSync } from "node:child_process";

const checks = [
  {
    name: "msp-internal",
    dir: "web/packages/msp-internal/dist/msp-internal",
    maxBr: Number(process.env.MSP_MAX_BR_BYTES),
  },
  {
    name: "msp-internal-silent",
    dir: "web/packages/msp-internal/dist/msp-internal-silent",
    maxBr: Number(process.env.MSP_SILENT_MAX_BR_BYTES),
  },
];

const fmt = (n) =>
  n >= 1024 * 1024 ? `${(n / (1024 * 1024)).toFixed(2)} MiB` : `${(n / 1024).toFixed(1)} KiB`;

for (const check of checks) {
  const files = fs.readdirSync(check.dir);
  const wasmFile = files.find((f) => f.endsWith(".wasm"));
  if (!wasmFile) {
    throw new Error(`No .wasm file found in ${check.dir}`);
  }
  const wasmAbs = path.resolve(check.dir, wasmFile);
  const bgJsAbs = path.resolve(check.dir, "ruffle_web.js");
  const rawBuf = fs.readFileSync(wasmAbs);
  const gzBuf = zlib.gzipSync(rawBuf, { level: 9 });
  const brBuf = zlib.brotliCompressSync(rawBuf, {
    params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 11 },
  });

  console.log(
    `${check.name}: raw=${fmt(rawBuf.length)} gz=${fmt(gzBuf.length)} br=${fmt(brBuf.length)} (budget=${fmt(check.maxBr)})`,
  );

  if (brBuf.length > check.maxBr) {
    throw new Error(
      `${check.name} Brotli size ${brBuf.length} B exceeds budget ${check.maxBr} B`,
    );
  }

  // Fresh-process smoke check of required MSP WASM exports.
  execFileSync(
    process.execPath,
    [
      "--input-type=module",
      "-e",
      `
      import fs from "node:fs";
      import init, { CachedSwf, RuffleInstanceBuilder, RuffleHandle } from ${JSON.stringify("file://" + bgJsAbs)};
      await init({ module_or_path: fs.readFileSync(${JSON.stringify(wasmAbs)}) });
      const required = [
        ["CachedSwf.fromBytes", typeof CachedSwf?.fromBytes === "function"],
        ["RuffleInstanceBuilder", typeof RuffleInstanceBuilder === "function"],
        ["RuffleHandle.load_cached_swf", typeof RuffleHandle?.prototype?.load_cached_swf === "function"],
        ["RuffleHandle.set_idle_mode", typeof RuffleHandle?.prototype?.set_idle_mode === "function"],
        ["RuffleHandle.is_idle_mode", typeof RuffleHandle?.prototype?.is_idle_mode === "function"],
        ["RuffleHandle.collect_garbage", typeof RuffleHandle?.prototype?.collect_garbage === "function"],
        ["RuffleHandle.prune_unused_movie_libraries", typeof RuffleHandle?.prototype?.prune_unused_movie_libraries === "function"],
        ["RuffleHandle.render_frame", typeof RuffleHandle?.prototype?.render_frame === "function"],
        ["no prod debug_orphan_summary", RuffleHandle?.prototype?.debug_orphan_summary === undefined],
        ["no prod debug_leak_report", RuffleHandle?.prototype?.debug_leak_report === undefined],
      ];
      const missing = required.filter(([, ok]) => !ok).map(([name]) => name);
      if (missing.length > 0) {
        throw new Error("Missing WASM exports: " + missing.join(", "));
      }
      `,
    ],
    { stdio: "inherit" },
  );
}
EOF

echo ""
echo "All MSP Ruffle fork checks passed."
