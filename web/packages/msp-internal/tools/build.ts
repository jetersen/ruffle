import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = fileURLToPath(new URL(".", import.meta.url));
const pkgDir = path.resolve(__dirname, "..");
const repoRoot = path.resolve(pkgDir, "../../..");
const distDir = path.join(pkgDir, "dist");

type MspProfile = "msp-internal" | "msp-internal-silent";

const ALL_PROFILES: MspProfile[] = ["msp-internal", "msp-internal-silent"];

function detectBinary(cmd: string, args: string[] = ["--version"]): boolean {
    try {
        execFileSync(cmd, args, { stdio: "ignore" });
        return true;
    } catch {
        return false;
    }
}

function parseRequestedProfiles(): MspProfile[] {
    const flag = process.argv.find((arg) => arg.startsWith("--profile="));
    if (!flag) {
        return ALL_PROFILES;
    }
    const requested = flag.slice("--profile=".length) as MspProfile;
    if (!ALL_PROFILES.includes(requested)) {
        throw new Error(
            `Unknown profile "${requested}". Expected one of: ${ALL_PROFILES.join(", ")}`,
        );
    }
    return [requested];
}

function buildWasmProfile(
    profileFeature: MspProfile,
    cargoProfile: string,
    hasWasmOpt: boolean,
): void {
    const outDir = path.join(distDir, profileFeature);
    fs.rmSync(outDir, { recursive: true, force: true });
    fs.mkdirSync(outDir, { recursive: true });

    const rustFlags = [
        "--cfg=web_sys_unstable_apis",
        '--cfg=getrandom_backend="wasm_js"',
        "-Aunknown_lints",
        "-C",
        "target-feature=+bulk-memory,+simd128,+nontrapping-fptoint,+sign-ext,+reference-types",
    ];
    const totalRustFlags = process.env["RUSTFLAGS"]
        ? `${process.env["RUSTFLAGS"]} ${rustFlags.join(" ")}`
        : rustFlags.join(" ");

    console.log(
        `[msp-internal] Building WASM (${profileFeature}, cargo profile=${cargoProfile})...`,
    );
    execFileSync(
        "cargo",
        [
            "build",
            "--locked",
            "--package",
            "ruffle_web",
            "--target",
            "wasm32-unknown-unknown",
            "--profile",
            cargoProfile,
            "--no-default-features",
            "--features",
            profileFeature,
        ],
        {
            cwd: repoRoot,
            stdio: "inherit",
            env: {
                ...process.env,
                RUSTFLAGS: totalRustFlags,
            },
        },
    );

    const rawWasmPath = path.join(
        repoRoot,
        "target",
        "wasm32-unknown-unknown",
        cargoProfile,
        "ruffle_web.wasm",
    );

    console.log(`[msp-internal] Running wasm-bindgen (${profileFeature})...`);
    execFileSync(
        "wasm-bindgen",
        [
            rawWasmPath,
            "--target",
            "web",
            "--out-dir",
            outDir,
            "--out-name",
            "ruffle_web",
            "--omit-default-module-path",
            "--reference-types",
        ],
        { stdio: "inherit" },
    );

    const wasmOutPath = path.join(outDir, "ruffle_web_bg.wasm");
    if (hasWasmOpt) {
        const optLevel = process.env["WASM_OPT_LEVEL"] ?? "-Os";
        console.log(
            `[msp-internal] Running wasm-opt ${optLevel} (${profileFeature})...`,
        );
        execFileSync(
            "wasm-opt",
            [
                "-o",
                wasmOutPath,
                optLevel,
                "--enable-reference-types",
                "--enable-simd",
                "--enable-bulk-memory",
                "--enable-nontrapping-float-to-int",
                "--enable-sign-ext",
                wasmOutPath,
            ],
            { stdio: "inherit" },
        );
    } else {
        console.warn(
            "[msp-internal] wasm-opt not found; skipping post-link WASM optimization.",
        );
    }

    const wasmBindgenJsPath = path.join(outDir, "ruffle_web.js");
    const generatedJs = fs.readFileSync(wasmBindgenJsPath, "utf8");
    const isProduction = process.env["NODE_ENV"] !== "development";

    if (isProduction) {
        const minified = esbuild.transformSync(generatedJs, {
            loader: "js",
            minify: true,
            target: "es2021",
        });
        fs.writeFileSync(wasmBindgenJsPath, minified.code);
    }

    if (generatedJs.includes("./ruffle-imports.js")) {
        esbuild.buildSync({
            entryPoints: [path.join(pkgDir, "src", "ruffle-imports.ts")],
            outfile: path.join(outDir, "ruffle-imports.js"),
            bundle: false,
            format: "esm",
            minify: isProduction,
            target: "es2021",
        });
    }

    // Bundle the slim TypeScript wrapper as a clean ESM module keeping `./ruffle_web.js`
    // and `./ruffle_web_bg.wasm` external so Blazor / Vite / browser ESM can load them natively.
    esbuild.buildSync({
        entryPoints: [path.join(pkgDir, "src", "index.ts")],
        outfile: path.join(outDir, "index.js"),
        bundle: true,
        format: "esm",
        minify: isProduction,
        sourcemap: true,
        target: "es2021",
        external: ["./ruffle_web.js", "./ruffle_web_bg.wasm"],
    });

    const wasmBytes = fs.statSync(wasmOutPath).size;
    const jsBytes = fs.statSync(path.join(outDir, "index.js")).size;
    console.log(
        `[msp-internal] Built ${profileFeature}: wasm=${(wasmBytes / 1024 / 1024).toFixed(2)} MiB, wrapper=${(jsBytes / 1024).toFixed(1)} KiB`,
    );
}

const profiles = parseRequestedProfiles();
const cargoProfile = process.env["CARGO_PROFILE"] ?? "web-wasm-msp";
const hasWasmOpt = detectBinary("wasm-opt");

if (!detectBinary("wasm-bindgen")) {
    throw new Error(
        "wasm-bindgen CLI is required on PATH (version matching workspace Cargo.toml).",
    );
}

for (const profile of profiles) {
    buildWasmProfile(profile, cargoProfile, hasWasmOpt);
}

// Emit shared `.d.ts` declarations.
execFileSync("npx", ["tsc", "--build", "--force"], {
    cwd: pkgDir,
    stdio: "inherit",
});
