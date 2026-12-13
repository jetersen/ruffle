import { expect } from "chai";
import { JSDOM } from "jsdom";
import {
    MspRufflePlayer,
    composeFetchPolicies,
    createCorsReadOnlyFetchPolicy,
    createOverlayFetchPolicy,
    type FetchHandler,
    type WasmRuffleHandle,
    type WasmRuffleInstanceBuilder,
} from "../src/index.js";

interface MockBridge {
    onCallbackAvailable(name: string): void;
    invokeExternalInterface(name: string, args: unknown[]): unknown;
    setMetadata(metadata: unknown): void;
}

function createMockRuntime(opts?: {
    buildDelayMs?: number;
    rendererName?: string;
    onRenderFrame?: () => void;
    onToBlob?: (type: string, quality?: number) => Blob;
}) {
    const calls: string[] = [];
    let capturedBridge: MockBridge | null = null;
    let capturedFetchHandler: FetchHandler | undefined;
    let lastLoadData: {
        bytes: Uint8Array;
        params: Record<string, string>;
        swfName: string;
    } | null = null;
    let destroyed = false;
    let freed = false;
    let builderFreed = false;
    const exposedCallbacks = new Map<string, (...args: unknown[]) => unknown>();
    let idleMode = false;

    const dom = new JSDOM(
        "<!doctype html><html><body><div id='host'></div></body></html>",
    );
    const doc = dom.window.document;
    const host = doc.getElementById("host") as HTMLElement;
    const canvas = doc.createElement("canvas");
    canvas.width = 320;
    canvas.height = 240;

    // Stub canvas.toBlob / toDataURL so we can verify render_frame() runs BEFORE snapshot.
    canvas.toBlob = (cb, type = "image/png", quality?: number) => {
        calls.push(`toBlob:${type}`);
        const blob =
            opts?.onToBlob?.(type, quality) ??
            new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type });
        cb(blob);
    };
    canvas.toDataURL = (type = "image/png") => {
        calls.push(`toDataURL:${type}`);
        return `data:${type};base64,iVBORw0KGgo=`;
    };

    const handle: WasmRuffleHandle = {
        stream_from: (url, params) => {
            calls.push(`stream_from:${url}:${JSON.stringify(params)}`);
        },
        load_data: (swfData, params, swfName) => {
            calls.push(`load_data:${swfName}:${swfData.byteLength}`);
            lastLoadData = { bytes: swfData, params, swfName };
        },
        load_cached_swf: (_cached, params) => {
            calls.push(`load_cached_swf:${JSON.stringify(params)}`);
        },
        play: () => calls.push("play"),
        pause: () => calls.push("pause"),
        is_playing: () => true,
        set_idle_mode: (idle) => {
            idleMode = idle;
            calls.push(`set_idle_mode:${idle}`);
        },
        is_idle_mode: () => idleMode,
        collect_garbage: () => calls.push("collect_garbage"),
        prune_unused_movie_libraries: () => {
            calls.push("prune_unused_movie_libraries");
            return 3;
        },
        volume: () => 1,
        set_volume: (v) => calls.push(`set_volume:${v}`),
        renderer_name: () => opts?.rendererName ?? "wgpu-webgpu",
        renderer_debug_info: () => "WebGPU mock",
        call_exposed_callback: (name, args) => {
            const fn = exposedCallbacks.get(name);
            return fn ? fn(...args) : undefined;
        },
        set_trace_observer: () => {},
        canvas: () => canvas,
        render_frame: () => {
            calls.push("render_frame");
            opts?.onRenderFrame?.();
        },
        destroy: () => {
            calls.push("destroy");
            destroyed = true;
        },
        free: () => {
            calls.push("free");
            freed = true;
        },
    };

    const builder: WasmRuffleInstanceBuilder = {
        setAllowScriptAccess: () => {},
        setBackgroundColor: () => {},
        setUpgradeToHttps: () => {},
        setCompatibilityRules: () => {},
        setLetterbox: () => {},
        setBaseUrl: () => {},
        setShowMenu: () => {},
        setAllowFullscreen: () => {},
        setStageAlign: () => {},
        setForceAlign: () => {},
        setQuality: () => {},
        setScale: () => {},
        setForceScale: () => {},
        setFrameRate: () => {},
        setWmode: () => {},
        setLogLevel: () => {},
        setMaxExecutionDuration: () => {},
        setPlayerVersion: () => {},
        setPreferredRenderer: (r) => calls.push(`preferredRenderer:${r}`),
        setOpenUrlMode: () => {},
        setAllowNetworking: () => {},
        setCredentialAllowList: () => {},
        setPlayerRuntime: () => {},
        setVolume: () => {},
        setScrollingBehavior: () => {},
        setDeviceFontRenderer: () => {},
        setFetchHandler: (handler) => {
            capturedFetchHandler = handler;
        },
        addFont: () => {},
        setDefaultFont: () => {},
        addUrlRewriteRule: () => {},
        build: async (_parent, jsPlayer) => {
            capturedBridge = jsPlayer as unknown as MockBridge;
            if (opts?.buildDelayMs) {
                await new Promise((r) => setTimeout(r, opts.buildDelayMs));
            }
            return handle;
        },
        free: () => {
            builderFreed = true;
        },
    };

    return {
        host,
        canvas,
        calls,
        exposedCallbacks,
        runtimeLoader: async () => builder,
        get bridge() {
            return capturedBridge;
        },
        get fetchHandler() {
            return capturedFetchHandler;
        },
        get lastLoadData() {
            return lastLoadData;
        },
        get destroyed() {
            return destroyed;
        },
        get freed() {
            return freed;
        },
        get builderFreed() {
            return builderFreed;
        },
    };
}

describe("MspRufflePlayer", () => {
    it("isolates ExternalInterface callbacks per player instance without touching globals", async () => {
        const mockA = createMockRuntime();
        const mockB = createMockRuntime();
        const receivedA: unknown[] = [];
        const receivedB: unknown[] = [];

        const playerA = new MspRufflePlayer(mockA.host, {
            runtimeLoader: mockA.runtimeLoader,
        });
        const playerB = new MspRufflePlayer(mockB.host, {
            runtimeLoader: mockB.runtimeLoader,
        });

        const unsubA = playerA.onCallback("onAvatarReady", (id) => {
            receivedA.push(id);
            return `A:${String(id)}`;
        });
        playerB.onCallback("onAvatarReady", (id) => {
            receivedB.push(id);
            return `B:${String(id)}`;
        });

        await Promise.all([playerA.initialize(), playerB.initialize()]);

        expect(
            mockA.bridge!.invokeExternalInterface("onAvatarReady", [101]),
        ).to.equal("A:101");
        expect(
            mockB.bridge!.invokeExternalInterface("onAvatarReady", [202]),
        ).to.equal("B:202");
        expect(receivedA).to.deep.equal([101]);
        expect(receivedB).to.deep.equal([202]);

        // Unsubscribing A must not affect B and unknown callbacks return undefined (no global eval).
        unsubA();
        expect(
            mockA.bridge!.invokeExternalInterface("onAvatarReady", [303]),
        ).to.equal(undefined);
        expect(
            mockB.bridge!.invokeExternalInterface("onAvatarReady", [404]),
        ).to.equal("B:404");

        playerA.dispose();
        playerB.dispose();
    });

    it("supports fallbackCallbackHandler and JS -> Flash callFlash()", async () => {
        const mock = createMockRuntime();
        mock.exposedCallbacks.set("setPose", (pose) => `pose:${String(pose)}`);

        const fallbackCalls: [string, unknown[]][] = [];
        const player = new MspRufflePlayer(mock.host, {
            runtimeLoader: mock.runtimeLoader,
            fallbackCallbackHandler: (name, args) => {
                fallbackCalls.push([name, args]);
                return "handled";
            },
        });

        await player.initialize();
        mock.bridge!.onCallbackAvailable("setPose");

        expect(player.hasFlashCallback("setPose")).to.equal(true);
        expect(player.callFlash("setPose", "wave")).to.equal("pose:wave");
        expect(
            mock.bridge!.invokeExternalInterface("dynamicFn", [1, "x"]),
        ).to.equal("handled");
        expect(fallbackCalls).to.deep.equal([["dynamicFn", [1, "x"]]]);

        player.dispose();
    });

    it("loads raw SWF bytes directly with virtual URL and parameters", async () => {
        const mock = createMockRuntime();
        const player = new MspRufflePlayer(mock.host, {
            runtimeLoader: mock.runtimeLoader,
        });

        const swf = new Uint8Array([0x43, 0x57, 0x53, 0x0a]);
        await player.loadBytes(swf, {
            url: "https://assets.msp.internal/avatar-viewer.swf",
            parameters: { avatarId: "42", env: "prod" },
        });

        expect(mock.lastLoadData).to.not.equal(null);
        expect(mock.lastLoadData!.bytes).to.deep.equal(swf);
        expect(mock.lastLoadData!.swfName).to.equal(
            "https://assets.msp.internal/avatar-viewer.swf",
        );
        expect(mock.lastLoadData!.params).to.deep.equal({
            avatarId: "42",
            env: "prod",
        });
        expect(mock.builderFreed).to.equal(true);

        player.dispose();
    });

    it("supports loadCachedSwf, idle mode toggling, GC, and unused asset pruning", async () => {
        const mock = createMockRuntime();
        const player = new MspRufflePlayer(mock.host, {
            runtimeLoader: mock.runtimeLoader,
        });

        const fakeCached = { uncompressedLength: 1024, free: () => {} };
        await player.loadCachedSwf(fakeCached, { chrome: "0", still: "1" });
        expect(mock.calls).to.include(
            'load_cached_swf:{"chrome":"0","still":"1"}',
        );

        player.setIdle(true);
        expect(player.isIdle).to.equal(true);
        player.setIdle(false);
        expect(player.isIdle).to.equal(false);

        player.collectGarbage();
        expect(player.pruneUnusedAssets()).to.equal(3);
        expect(mock.calls).to.include("collect_garbage");
        expect(mock.calls).to.include("prune_unused_movie_libraries");

        player.dispose();
    });

    it("renders synchronously before toBlob / toBytes / toDataURL on WebGPU/WebGL", async () => {
        const mock = createMockRuntime({ rendererName: "wgpu-webgpu" });
        const player = new MspRufflePlayer(mock.host, {
            runtimeLoader: mock.runtimeLoader,
        });
        await player.initialize();

        expect(player.rendererName).to.equal("wgpu-webgpu");

        mock.calls.length = 0;
        const blob = await player.toBlob({ type: "image/png" });
        expect(blob.type).to.equal("image/png");
        expect(mock.calls).to.deep.equal(["render_frame", "toBlob:image/png"]);

        mock.calls.length = 0;
        const bytes = await player.toBytes({
            type: "image/webp",
            quality: 0.9,
        });
        expect(bytes).to.be.instanceOf(Uint8Array);
        expect(bytes.byteLength).to.equal(4);
        expect(mock.calls).to.deep.equal(["render_frame", "toBlob:image/webp"]);

        mock.calls.length = 0;
        const dataUrl = player.toDataURL("image/png");
        expect(dataUrl).to.match(/^data:image\/png;base64,/);
        expect(mock.calls).to.deep.equal([
            "render_frame",
            "toDataURL:image/png",
        ]);

        player.dispose();
    });

    it("deterministically releases resources on dispose() and handles disposal mid-init", async () => {
        // 1. Standard idempotent disposal
        const mock = createMockRuntime();
        const player = new MspRufflePlayer(mock.host, {
            runtimeLoader: mock.runtimeLoader,
        });
        await player.initialize();
        mock.calls.length = 0;

        player.dispose();
        player.dispose(); // idempotent

        expect(player.isDisposed).to.equal(true);
        expect(mock.destroyed).to.equal(true);
        expect(mock.freed).to.equal(true);
        expect(mock.calls).to.deep.equal(["destroy", "free"]);
        expect(() => player.renderFrame()).to.throw(/disposed/);

        // 2. Disposal while async GPU initialization is still in-flight
        const slowMock = createMockRuntime({ buildDelayMs: 30 });
        const slowPlayer = new MspRufflePlayer(slowMock.host, {
            runtimeLoader: slowMock.runtimeLoader,
        });
        const initPromise = slowPlayer.initialize();
        slowPlayer.dispose();

        let threw = false;
        try {
            await initPromise;
        } catch {
            threw = true;
        }
        expect(threw).to.equal(true);
        expect(slowMock.destroyed).to.equal(true);
        expect(slowMock.freed).to.equal(true);
    });
});

describe("Fetch policies", () => {
    it("enforces read-only CORS allowlist for Moderation", async () => {
        const fetched: { input: string; init: RequestInit | undefined }[] = [];
        const policy = createCorsReadOnlyFetchPolicy({
            allowedHosts: ["cdn.msp.internal", ".assets.msp.internal"],
            fetchImpl: async (input, init) => {
                fetched.push({ input: String(input), init });
                return new Response("ok", { status: 200 });
            },
        });

        // Allowed exact host + GET
        const okRes = await policy(
            new Request("https://cdn.msp.internal/movie/123.mp3", {
                method: "GET",
            }),
        );
        expect(okRes?.status).to.equal(200);
        expect(fetched[0]?.init?.mode).to.equal("cors");
        expect(fetched[0]?.init?.credentials).to.equal("omit");

        // Allowed subdomain wildcard
        const subRes = await policy(
            new Request("https://eu.assets.msp.internal/clothes/1.swf"),
        );
        expect(subRes?.status).to.equal(200);

        // Blocked POST method
        expect(() =>
            policy(
                new Request("https://cdn.msp.internal/api/write", {
                    method: "POST",
                }),
            ),
        ).to.throw(/non-read-only/);

        // Blocked non-allowlisted host
        expect(() =>
            policy(new Request("https://evil.example/steal.swf")),
        ).to.throw(/disallowed host/);

        // Blocked non-HTTPS scheme
        expect(() =>
            policy(new Request("http://cdn.msp.internal/insecure.swf")),
        ).to.throw(/disallowed URL scheme/);
    });

    it("supports previewPut overlay and composes with read-only CORS policy", async () => {
        const overlayBytes = new Uint8Array([1, 2, 3, 4]);
        const overlay = createOverlayFetchPolicy((url) => {
            if (url.endsWith("/preview-item.swf")) {
                return {
                    bytes: overlayBytes,
                    contentType: "application/x-shockwave-flash",
                };
            }
            return null;
        });

        const corsPolicy = createCorsReadOnlyFetchPolicy({
            allowedHosts: ["cdn.msp.internal"],
            fetchImpl: async () => new Response("from-cdn", { status: 200 }),
        });

        const combined = composeFetchPolicies(overlay, corsPolicy);

        // Overlay hit returns synthetic bytes without hitting CDN
        const hit = await combined(
            new Request("https://cdn.msp.internal/clothes/preview-item.swf"),
        );
        expect(hit).to.not.equal(null);
        expect(hit!.headers.get("Content-Type")).to.equal(
            "application/x-shockwave-flash",
        );
        expect(new Uint8Array(await hit!.arrayBuffer())).to.deep.equal(
            overlayBytes,
        );

        // Overlay miss falls through to CORS allowlist policy
        const miss = await combined(
            new Request("https://cdn.msp.internal/clothes/real-item.swf"),
        );
        expect(await miss!.text()).to.equal("from-cdn");

        // Overlay miss on disallowed host is still blocked
        let blocked = false;
        try {
            await combined(new Request("https://untrusted.example/x.swf"));
        } catch {
            blocked = true;
        }
        expect(blocked).to.equal(true);
    });
});
