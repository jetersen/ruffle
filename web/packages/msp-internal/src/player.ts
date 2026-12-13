import type { FetchHandler } from "./fetch-policy.js";

export type ExternalCallback = (...args: unknown[]) => unknown;

export type PreferredRenderer = "webgpu" | "webgl";

export interface MovieMetadata {
    width: number;
    height: number;
    frameRate: number;
    numFrames: number;
    swfVersion: number;
    backgroundColor: string | null;
    isActionScript3: boolean;
    uncompressedLength: number;
}

export interface OrphanBucket {
    kind: string;
    className: string;
    movieUrl: string;
    name: string;
    count: number;
    playingCount: number;
    maxTotalFrames: number;
    sampleCurrentFrame: number;
    subtreeObjects: number;
}

export interface OrphanSummary {
    totalEntries: number;
    liveOrphans: number;
    playingOrphans: number;
    buckets: OrphanBucket[];
}

export interface BroadcastBucket {
    eventName: string;
    className: string;
    kind: string;
    count: number;
}

export interface PlayerRuntimeStats {
    gcCount: number;
    movieLibraries: number;
    avm2ClassRegistry: number;
    stageObjects: number;
    orphans: number;
    broadcastListeners: number;
    activeLoaders: number;
    activeTimers: number;
    stageDomainDefs: number;
    stageDomainClasses: number;
}

export interface LeakReport {
    stats: PlayerRuntimeStats;
    orphans: OrphanSummary;
    broadcastBuckets: BroadcastBucket[];
    movieLibraryUrls: [string, number][];
    stageClassCounts: [string, number][];
}

export interface WasmCachedSwf {
    readonly uncompressedLength: number;
    free(): void;
}

export interface WasmRuffleHandle {
    stream_from(movieUrl: string, parameters: Record<string, string>): void;
    load_data(
        swfData: Uint8Array,
        parameters: Record<string, string>,
        swfName: string,
    ): void;
    load_cached_swf(
        cached: WasmCachedSwf,
        parameters: Record<string, string>,
    ): void;
    play(): void;
    pause(): void;
    is_playing(): boolean;
    set_idle_mode(idle: boolean): void;
    is_idle_mode(): boolean;
    collect_garbage(): void;
    prune_unused_movie_libraries(): number;
    debug_orphan_summary?(): OrphanSummary | null;
    debug_leak_report?(): LeakReport | null;
    volume(): number;
    set_volume(value: number): void;
    renderer_name(): string | null;
    renderer_debug_info(): string | null;
    call_exposed_callback(name: string, args: unknown[]): unknown;
    set_trace_observer(observer: unknown): void;
    canvas(): HTMLCanvasElement | undefined;
    render_frame(): void;
    destroy(): void;
    free(): void;
}

export interface WasmRuffleInstanceBuilder {
    setAllowScriptAccess(value: boolean): void;
    setBackgroundColor(value: number | undefined): void;
    setUpgradeToHttps(value: boolean): void;
    setCompatibilityRules(value: boolean): void;
    setLetterbox(value: string): void;
    setBaseUrl(value: string | undefined): void;
    setShowMenu(value: boolean): void;
    setAllowFullscreen(value: boolean): void;
    setStageAlign(value: string): void;
    setForceAlign(value: boolean): void;
    setQuality(value: string): void;
    setScale(value: string): void;
    setForceScale(value: boolean): void;
    setFrameRate(value: number | undefined): void;
    setWmode(value: string | undefined): void;
    setLogLevel(value: string): void;
    setMaxExecutionDuration(value: number): void;
    setPlayerVersion(value: number | undefined): void;
    setPreferredRenderer(value: string | undefined): void;
    setOpenUrlMode(value: string): void;
    setAllowNetworking(value: string): void;
    setCredentialAllowList(value: string[]): void;
    setPlayerRuntime(value: string): void;
    setVolume(value: number): void;
    setScrollingBehavior(value: string): void;
    setDeviceFontRenderer(value: string): void;
    setFetchHandler(handler: FetchHandler | undefined): void;
    addFont(fontName: string, data: Uint8Array): void;
    setDefaultFont(defaultName: string, fonts: string[]): void;
    addUrlRewriteRule(regexp: RegExp, replacement: string): void;
    build(
        parent: HTMLElement,
        jsPlayer: InternalJsPlayerBridge,
    ): Promise<WasmRuffleHandle>;
    free?(): void;
}

export interface WasmRuntimeModule {
    default(moduleOrPath?: unknown): Promise<unknown>;
    RuffleInstanceBuilder: new () => WasmRuffleInstanceBuilder;
    CachedSwf: {
        fromBytes(swfData: Uint8Array, movieUrl: string): WasmCachedSwf;
    };
}

export interface MspPlayerOptions {
    /**
     * Explicit URL or `WebAssembly.Module` for `ruffle_web_bg.wasm`.
     * Defaults to `./ruffle_web_bg.wasm` resolved relative to this ES module.
     */
    wasmUrl?: string | URL | WebAssembly.Module | Response;
    /**
     * Preferred GPU renderer (`"webgpu"` by default, automatically falling back to `"webgl"`).
     */
    preferredRenderer?: PreferredRenderer;
    /**
     * Enable `ExternalInterface` calls between ActionScript and this player instance.
     * Defaults to `true` because calls are isolated to this instance's callback table.
     */
    allowScriptAccess?: boolean;
    allowNetworking?: "all" | "internal" | "none";
    openUrlMode?: "allow" | "confirm" | "deny";
    backgroundColor?: string | number;
    wmode?: "window" | "opaque" | "transparent";
    scale?: "exactfit" | "noborder" | "noscale" | "showall";
    forceScale?: boolean;
    salign?: string;
    forceAlign?: boolean;
    letterbox?: "off" | "fullscreen" | "on";
    quality?:
        | "low"
        | "medium"
        | "high"
        | "best"
        | "8x8"
        | "8x8linear"
        | "16x16"
        | "16x16linear";
    frameRate?: number;
    baseUrl?: string;
    upgradeToHttps?: boolean;
    maxExecutionDuration?: number;
    playerVersion?: number;
    playerRuntime?: "flashPlayer" | "air";
    volume?: number;
    logLevel?: "error" | "warn" | "info" | "debug" | "trace";
    scrollingBehavior?: "always" | "never" | "smart";
    deviceFontRenderer?: "embedded" | "canvas";
    credentialAllowList?: string[];
    urlRewriteRules?: [RegExp, string][];
    /**
     * Per-instance URL/fetch policy hook (CORS allowlist, `previewPut` overlay, etc.).
     */
    fetchHandler?: FetchHandler;
    /**
     * Initial instance-scoped `ExternalInterface` callback map.
     */
    callbacks?: Record<string, ExternalCallback>;
    /**
     * Optional catch-all handler for `ExternalInterface.call(name, ...args)` when `name`
     * is not registered via `onCallback`. Never falls back to global `window.*`.
     */
    fallbackCallbackHandler?: (name: string, args: unknown[]) => unknown;
    /**
     * Virtual DOM object ID returned to ActionScript's `ExternalInterface.objectID`.
     */
    objectId?: string;
    onMetadata?: (metadata: MovieMetadata) => void;
    onFlashCallbackAvailable?: (name: string) => void;
    onFsCommand?: (command: string, args: string) => void;
    onLoadError?: (invalidSwf: boolean, message: string) => void;
    onPanic?: (error: Error) => void;
    /**
     * Optional injected runtime loader for testing or custom bundling.
     */
    runtimeLoader?: () => Promise<WasmRuffleInstanceBuilder>;
}

export interface LoadBytesOptions {
    parameters?: Record<string, string>;
    /**
     * Virtual SWF URL (absolute URL or filename) exposed to `loaderInfo.url` and used
     * as the base for relative asset loads. Defaults to `"movie.swf"`.
     */
    url?: string;
    swfName?: string;
}

export interface CaptureFrameOptions {
    width?: number;
    height?: number;
}

export interface CaptureBlobOptions extends CaptureFrameOptions {
    type?: string;
    quality?: number;
}

/**
 * Minimal duck-typed bridge object passed to Rust's `JavascriptPlayer` extern.
 * Contains zero DOM UI/context-menu/splash/fluent machinery.
 */
interface InternalJsPlayerBridge {
    onCallbackAvailable(name: string): void;
    invokeExternalInterface(name: string, args: unknown[]): unknown;
    getObjectId(): string | undefined;
    callFSCommand(command: string, args: string): boolean;
    panic(error: Error): void;
    displayRootMovieDownloadFailedMessage(
        invalidSwf: boolean,
        fetchError: string,
    ): void;
    displayRestoredFromBfcacheMessage(): void;
    displayMessage(message: string): void;
    readonly isFullscreen: boolean;
    setFullscreen(isFull: boolean): void;
    setMetadata(metadata: MovieMetadata): void;
    openVirtualKeyboard(): void;
    closeVirtualKeyboard(): void;
    isVirtualKeyboardFocused(): boolean;
    displayUnsupportedVideo(url: string): void;
    displayClipboardModal(accessDenied: boolean): void;
    suppressContextMenu(): void;
}

const initCache = new Map<string, Promise<WasmRuntimeModule>>();

async function loadDefaultRuntimeModule(
    wasmUrl?: string | URL | WebAssembly.Module | Response,
): Promise<WasmRuntimeModule> {
    const cacheKey =
        typeof wasmUrl === "string"
            ? wasmUrl
            : wasmUrl instanceof URL
              ? wasmUrl.href
              : wasmUrl === undefined
                ? "__default__"
                : "__custom__";

    if (cacheKey !== "__custom__") {
        const cached = initCache.get(cacheKey);
        if (cached) {
            return cached;
        }
    }

    const promise = (async () => {
        // @ts-expect-error Generated alongside the bundle by `tools/build.ts`.
        const mod: WasmRuntimeModule = await import("./ruffle_web.js");
        const moduleOrPath =
            wasmUrl ?? new URL("./ruffle_web_bg.wasm", import.meta.url);
        await mod.default({ module_or_path: moduleOrPath });
        return mod;
    })();

    if (cacheKey !== "__custom__") {
        initCache.set(cacheKey, promise);
        promise.catch(() => {
            initCache.delete(cacheKey);
        });
    }
    return promise;
}

/**
 * Eagerly fetches and compiles the slim Ruffle WASM module so subsequent
 * `createMspPlayer()` calls start immediately.
 */
export async function preloadMspRuffle(
    wasmUrl?: string | URL | WebAssembly.Module | Response,
): Promise<void> {
    await loadDefaultRuntimeModule(wasmUrl);
}

/**
 * Pre-decompresses and parses an immutable viewer SWF (e.g. `MSP1ContentViewer.swf`
 * or `AvatarViewer.swf`) once in WASM memory so multiple `MspRufflePlayer` cards can
 * reuse it in O(1) via `player.loadCachedSwf()` without repeating LZMA decompression.
 */
export async function createCachedSwf(
    bytes: Uint8Array | ArrayBuffer,
    url = "movie.swf",
    wasmUrl?: string | URL | WebAssembly.Module | Response,
): Promise<WasmCachedSwf> {
    const mod = await loadDefaultRuntimeModule(wasmUrl);
    const data = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    return mod.CachedSwf.fromBytes(data, url);
}

function parseColor(color: string | number): number | undefined {
    if (typeof color === "number") {
        return color & 0xffffff;
    }
    const hex = color.startsWith("#") ? color.slice(1) : color;
    if (hex.length < 6) {
        return undefined;
    }
    const parsed = Number.parseInt(hex.slice(0, 6), 16);
    return Number.isNaN(parsed) ? undefined : parsed;
}

function sanitizeParameters(
    parameters?: Record<string, string>,
): Record<string, string> {
    if (!parameters) {
        return {};
    }
    const out: Record<string, string> = {};
    for (const [key, value] of Object.entries(parameters)) {
        out[key] = String(value);
    }
    return out;
}

/**
 * Slim, Blazor-friendly Ruffle player wrapper with:
 * - Instance-scoped `ExternalInterface` dispatch (zero `window.*` collisions)
 * - Direct WebGPU/WebGL frame capture (`captureFrame`, `toBlob`, `toBytes`, `toDataURL`)
 * - Deterministic `dispose()` releasing GPU contexts, DOM listeners, and WASM memory
 * - Direct `loadBytes(Uint8Array)` and per-instance pluggable fetch policies
 */
export class MspRufflePlayer {
    private readonly container: HTMLElement;
    private readonly options: MspPlayerOptions;
    private readonly callbacks = new Map<string, ExternalCallback>();
    private readonly flashCallbacks = new Set<string>();
    private fallbackCallbackHandler:
        ((name: string, args: unknown[]) => unknown) | null;
    private handle: WasmRuffleHandle | null = null;
    private initPromise: Promise<WasmRuffleHandle> | null = null;
    private disposed = false;
    private currentMetadata: MovieMetadata | null = null;

    constructor(container: HTMLElement, options: MspPlayerOptions = {}) {
        this.container = container;
        this.options = options;
        this.fallbackCallbackHandler = options.fallbackCallbackHandler ?? null;
        if (options.callbacks) {
            this.setCallbacks(options.callbacks);
        }
    }

    public get isDisposed(): boolean {
        return this.disposed;
    }

    public get metadata(): MovieMetadata | null {
        return this.currentMetadata;
    }

    public get canvas(): HTMLCanvasElement | null {
        return this.handle?.canvas() ?? null;
    }

    public get rendererName(): string | null {
        return this.handle?.renderer_name() ?? null;
    }

    public get rendererDebugInfo(): string | null {
        return this.handle?.renderer_debug_info() ?? null;
    }

    public get isPlaying(): boolean {
        return this.handle?.is_playing() ?? false;
    }

    public get isIdle(): boolean {
        return this.handle?.is_idle_mode() ?? false;
    }

    /**
     * Pauses or resumes the 60Hz `requestAnimationFrame` loop. Ideal after a `still=1`
     * preview has fired `mspContentLoaded`/`mspAvatarLoaded` so grid cards use 0% CPU.
     */
    public setIdle(idle: boolean): void {
        this.handle?.set_idle_mode(idle);
    }

    /**
     * Forces a full garbage collection cycle on the player's WASM arena.
     */
    public collectGarbage(): void {
        this.handle?.collect_garbage();
    }

    /**
     * Evicts unloaded child SWF libraries (and their GPU shapes/textures), trims idle
     * WebGPU pools, and runs a full GC sweep. Returns the number of evicted libraries.
     */
    public pruneUnusedAssets(): number {
        return this.handle?.prune_unused_movie_libraries() ?? 0;
    }

    /**
     * Walks live `OrphanManager` entries on demand (zero overhead during normal frames).
     */
    public debugOrphanSummary(): OrphanSummary | null {
        return this.handle?.debug_orphan_summary?.() ?? null;
    }

    /**
     * Collects a full on-demand GC/orphan/broadcast/library leak report (for Blazor DevTools).
     */
    public debugLeakReport(): LeakReport | null {
        return this.handle?.debug_leak_report?.() ?? null;
    }

    public get volume(): number {
        return this.handle?.volume() ?? this.options.volume ?? 1;
    }

    public setVolume(value: number): void {
        this.handle?.set_volume(value);
    }

    public play(): void {
        this.handle?.play();
    }

    public pause(): void {
        this.handle?.pause();
    }

    public setTraceObserver(
        observer: ((message: string) => void) | null,
    ): void {
        this.handle?.set_trace_observer(observer ?? undefined);
    }

    /**
     * Registers an instance-scoped callback for ActionScript `ExternalInterface.call(name, ...args)`.
     * Returns an unsubscribe function. Never touches `window.*`.
     */
    public onCallback(name: string, fn: ExternalCallback): () => void {
        this.callbacks.set(name, fn);
        return () => {
            if (this.callbacks.get(name) === fn) {
                this.callbacks.delete(name);
            }
        };
    }

    public offCallback(name: string): void {
        this.callbacks.delete(name);
    }

    public setCallbacks(table: Record<string, ExternalCallback>): void {
        for (const [name, fn] of Object.entries(table)) {
            this.callbacks.set(name, fn);
        }
    }

    public setFallbackCallbackHandler(
        fn: ((name: string, args: unknown[]) => unknown) | null,
    ): void {
        this.fallbackCallbackHandler = fn;
    }

    /**
     * Invokes a callback exposed by ActionScript via `ExternalInterface.addCallback(name, fn)`.
     */
    public callFlash(name: string, ...args: unknown[]): unknown {
        const handle = this.requireActiveHandle();
        return handle.call_exposed_callback(name, args);
    }

    public hasFlashCallback(name: string): boolean {
        return this.flashCallbacks.has(name);
    }

    public getAvailableFlashCallbacks(): string[] {
        return Array.from(this.flashCallbacks);
    }

    /**
     * Initializes the underlying WASM/GPU player instance if not already initialized.
     */
    public async initialize(): Promise<void> {
        await this.ensureHandle();
    }

    /**
     * Loads a SWF directly from in-memory bytes (e.g. Blazor `byte[]` -> `Uint8Array`).
     */
    public async loadBytes(
        bytes: Uint8Array | ArrayBuffer,
        options: LoadBytesOptions = {},
    ): Promise<void> {
        const handle = await this.ensureHandle();
        const data =
            bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
        const swfName = options.url ?? options.swfName ?? "movie.swf";
        handle.load_data(data, sanitizeParameters(options.parameters), swfName);
    }

    /**
     * Loads a pre-decompressed `WasmCachedSwf` (from `createCachedSwf()`) in O(1)
     * without repeating JS->WASM byte copies or LZMA decompression.
     */
    public async loadCachedSwf(
        cached: WasmCachedSwf,
        parameters?: Record<string, string>,
    ): Promise<void> {
        const handle = await this.ensureHandle();
        handle.load_cached_swf(cached, sanitizeParameters(parameters));
    }

    /**
     * Streams a SWF from a URL (subject to any configured `fetchHandler` policy).
     */
    public async loadUrl(
        url: string,
        parameters?: Record<string, string>,
    ): Promise<void> {
        const handle = await this.ensureHandle();
        handle.stream_from(url, sanitizeParameters(parameters));
    }

    /**
     * Synchronously flushes viewport dimensions and renders the current frame into the
     * active WebGPU or WebGL canvas drawing buffer.
     */
    public renderFrame(): void {
        const handle = this.requireActiveHandle();
        handle.render_frame();
    }

    /**
     * Captures the current frame directly from WebGPU or WebGL as `ImageData`,
     * without requiring 2D canvas fallback.
     */
    public captureFrame(options: CaptureFrameOptions = {}): ImageData {
        const { canvas, width, height } = this.renderAndMeasure(options);
        const target = document.createElement("canvas");
        target.width = width;
        target.height = height;
        const ctx = target.getContext("2d");
        if (!ctx) {
            throw new Error("Unable to acquire 2D context for frame capture");
        }
        ctx.drawImage(canvas, 0, 0, width, height);
        return ctx.getImageData(0, 0, width, height);
    }

    /**
     * Captures the current frame directly from WebGPU or WebGL as an encoded image `Blob`
     * (e.g. `"image/png"`, `"image/webp"`), suitable for IndexedDB caching.
     */
    public toBlob(options: CaptureBlobOptions = {}): Promise<Blob> {
        const { canvas, width, height, needsResize } =
            this.renderAndMeasure(options);
        const type = options.type ?? "image/png";

        if (!needsResize) {
            // `canvas.toBlob` synchronously snapshots the just-rendered WebGPU/WebGL
            // drawing buffer before returning to the event loop.
            return new Promise<Blob>((resolve, reject) => {
                canvas.toBlob(
                    (blob) => {
                        if (blob) {
                            resolve(blob);
                        } else {
                            reject(new Error("Canvas toBlob() returned null"));
                        }
                    },
                    type,
                    options.quality,
                );
            });
        }

        if (typeof OffscreenCanvas !== "undefined") {
            const offscreen = new OffscreenCanvas(width, height);
            const ctx = offscreen.getContext("2d");
            if (!ctx) {
                return Promise.reject(
                    new Error("Unable to acquire OffscreenCanvas 2D context"),
                );
            }
            ctx.drawImage(canvas, 0, 0, width, height);
            const convertOpts: ImageEncodeOptions =
                options.quality !== undefined
                    ? { type, quality: options.quality }
                    : { type };
            return offscreen.convertToBlob(convertOpts);
        }

        const target = document.createElement("canvas");
        target.width = width;
        target.height = height;
        const ctx = target.getContext("2d");
        if (!ctx) {
            return Promise.reject(
                new Error("Unable to acquire 2D context for resized capture"),
            );
        }
        ctx.drawImage(canvas, 0, 0, width, height);
        return new Promise<Blob>((resolve, reject) => {
            target.toBlob(
                (blob) => {
                    if (blob) {
                        resolve(blob);
                    } else {
                        reject(new Error("Canvas toBlob() returned null"));
                    }
                },
                type,
                options.quality,
            );
        });
    }

    /**
     * Captures the current frame as encoded bytes (`Uint8Array`), ideal for
     * Blazor `IJSRuntime.InvokeAsync<byte[]>` and IndexedDB storage.
     */
    public async toBytes(
        options: CaptureBlobOptions = {},
    ): Promise<Uint8Array> {
        const blob = await this.toBlob(options);
        const buffer = await blob.arrayBuffer();
        return new Uint8Array(buffer);
    }

    /**
     * Captures the current frame directly from WebGPU or WebGL as a data URL.
     */
    public toDataURL(type = "image/png", quality?: number): string {
        const { canvas } = this.renderAndMeasure({});
        return canvas.toDataURL(type, quality);
    }

    /**
     * Captures the current frame directly from WebGPU or WebGL as an `ImageBitmap`.
     */
    public captureImageBitmap(
        options?: ImageBitmapOptions,
    ): Promise<ImageBitmap> {
        const { canvas } = this.renderAndMeasure({});
        return options
            ? createImageBitmap(canvas, options)
            : createImageBitmap(canvas);
    }

    /**
     * Deterministically tears down the player, releasing GPU contexts (WebGPU device /
     * WebGL context), DOM listeners, audio context, and WASM heap allocations.
     * Safe to call multiple times or while initialization is still in-flight.
     */
    public dispose(): void {
        if (this.disposed) {
            return;
        }
        this.disposed = true;
        this.initPromise = null;
        this.currentMetadata = null;
        this.callbacks.clear();
        this.flashCallbacks.clear();
        this.fallbackCallbackHandler = null;

        const handle = this.handle;
        this.handle = null;
        if (handle) {
            try {
                handle.destroy();
            } finally {
                handle.free();
            }
        }
    }

    private requireActiveHandle(): WasmRuffleHandle {
        if (this.disposed) {
            throw new Error("MspRufflePlayer has been disposed");
        }
        if (!this.handle) {
            throw new Error(
                "MspRufflePlayer is not initialized yet; call initialize(), loadBytes(), or loadUrl() first",
            );
        }
        return this.handle;
    }

    private renderAndMeasure(options: CaptureFrameOptions): {
        canvas: HTMLCanvasElement;
        width: number;
        height: number;
        needsResize: boolean;
    } {
        const handle = this.requireActiveHandle();
        handle.render_frame();
        const canvas = handle.canvas();
        if (!canvas) {
            throw new Error("Player has no active canvas");
        }
        const sourceWidth = canvas.width || canvas.clientWidth;
        const sourceHeight = canvas.height || canvas.clientHeight;
        if (sourceWidth <= 0 || sourceHeight <= 0) {
            throw new Error(
                `Cannot capture frame from zero-sized canvas (${sourceWidth}x${sourceHeight})`,
            );
        }
        const width = options.width ?? sourceWidth;
        const height = options.height ?? sourceHeight;
        const needsResize = width !== sourceWidth || height !== sourceHeight;
        return { canvas, width, height, needsResize };
    }

    private async ensureHandle(): Promise<WasmRuffleHandle> {
        if (this.disposed) {
            throw new Error("MspRufflePlayer has been disposed");
        }
        if (this.handle) {
            return this.handle;
        }
        if (this.initPromise) {
            return this.initPromise;
        }

        const promise = this.createHandle();
        this.initPromise = promise;
        try {
            const handle = await promise;
            if (this.disposed) {
                try {
                    handle.destroy();
                } finally {
                    handle.free();
                }
                throw new Error(
                    "MspRufflePlayer was disposed during initialization",
                );
            }
            this.handle = handle;
            return handle;
        } finally {
            if (this.initPromise === promise) {
                this.initPromise = null;
            }
        }
    }

    private async createHandle(): Promise<WasmRuffleHandle> {
        const builder = this.options.runtimeLoader
            ? await this.options.runtimeLoader()
            : new (
                  await loadDefaultRuntimeModule(this.options.wasmUrl)
              ).RuffleInstanceBuilder();

        try {
            this.configureBuilder(builder);
            const bridge = this.createBridge();
            return await builder.build(this.container, bridge);
        } finally {
            builder.free?.();
        }
    }

    private configureBuilder(builder: WasmRuffleInstanceBuilder): void {
        const opts = this.options;
        // Enable ExternalInterface by default since dispatch is strictly instance-scoped.
        builder.setAllowScriptAccess(opts.allowScriptAccess ?? true);
        builder.setAllowNetworking(opts.allowNetworking ?? "all");
        builder.setOpenUrlMode(opts.openUrlMode ?? "deny");
        builder.setShowMenu(false);
        builder.setCompatibilityRules(false);
        builder.setPreferredRenderer(opts.preferredRenderer ?? "webgpu");

        if (opts.backgroundColor !== undefined) {
            builder.setBackgroundColor(parseColor(opts.backgroundColor));
        }
        if (opts.wmode !== undefined) {
            builder.setWmode(opts.wmode);
        }
        if (opts.scale !== undefined) {
            builder.setScale(opts.scale);
        }
        if (opts.forceScale !== undefined) {
            builder.setForceScale(opts.forceScale);
        }
        if (opts.salign !== undefined) {
            builder.setStageAlign(opts.salign);
        }
        if (opts.forceAlign !== undefined) {
            builder.setForceAlign(opts.forceAlign);
        }
        if (opts.letterbox !== undefined) {
            builder.setLetterbox(opts.letterbox);
        }
        if (opts.quality !== undefined) {
            builder.setQuality(opts.quality);
        }
        if (opts.frameRate !== undefined) {
            builder.setFrameRate(opts.frameRate);
        }
        if (opts.baseUrl !== undefined) {
            builder.setBaseUrl(opts.baseUrl);
        }
        if (opts.upgradeToHttps !== undefined) {
            builder.setUpgradeToHttps(opts.upgradeToHttps);
        }
        if (opts.maxExecutionDuration !== undefined) {
            builder.setMaxExecutionDuration(opts.maxExecutionDuration);
        }
        if (opts.playerVersion !== undefined) {
            builder.setPlayerVersion(opts.playerVersion);
        }
        if (opts.playerRuntime !== undefined) {
            builder.setPlayerRuntime(opts.playerRuntime);
        }
        if (opts.volume !== undefined) {
            builder.setVolume(opts.volume);
        }
        if (opts.logLevel !== undefined) {
            builder.setLogLevel(opts.logLevel);
        }
        if (opts.scrollingBehavior !== undefined) {
            builder.setScrollingBehavior(opts.scrollingBehavior);
        }
        if (opts.deviceFontRenderer !== undefined) {
            builder.setDeviceFontRenderer(opts.deviceFontRenderer);
        }
        if (opts.credentialAllowList !== undefined) {
            builder.setCredentialAllowList(opts.credentialAllowList);
        }
        if (opts.urlRewriteRules !== undefined) {
            for (const [regexp, replacement] of opts.urlRewriteRules) {
                builder.addUrlRewriteRule(regexp, replacement);
            }
        }
        if (opts.fetchHandler !== undefined) {
            builder.setFetchHandler(opts.fetchHandler);
        }
    }

    private createBridge(): InternalJsPlayerBridge {
        return {
            onCallbackAvailable: (name: string) => {
                if (this.disposed) {
                    return;
                }
                this.flashCallbacks.add(name);
                this.options.onFlashCallbackAvailable?.(name);
            },
            invokeExternalInterface: (
                name: string,
                args: unknown[],
            ): unknown => {
                if (this.disposed) {
                    return undefined;
                }
                const handler = this.callbacks.get(name);
                if (handler) {
                    return handler(...args);
                }
                if (this.fallbackCallbackHandler) {
                    return this.fallbackCallbackHandler(name, args);
                }
                return undefined;
            },
            getObjectId: () => this.options.objectId,
            callFSCommand: (command: string, args: string): boolean => {
                if (this.disposed || !this.options.onFsCommand) {
                    return false;
                }
                this.options.onFsCommand(command, args);
                return true;
            },
            panic: (error: Error) => {
                this.options.onPanic?.(error);
            },
            displayRootMovieDownloadFailedMessage: (
                invalidSwf: boolean,
                fetchError: string,
            ) => {
                this.options.onLoadError?.(invalidSwf, fetchError);
            },
            displayRestoredFromBfcacheMessage: () => {},
            displayMessage: () => {},
            get isFullscreen(): boolean {
                return false;
            },
            setFullscreen: () => {},
            setMetadata: (metadata: MovieMetadata) => {
                if (this.disposed) {
                    return;
                }
                this.currentMetadata = metadata;
                this.options.onMetadata?.(metadata);
            },
            openVirtualKeyboard: () => {},
            closeVirtualKeyboard: () => {},
            isVirtualKeyboardFocused: () => false,
            displayUnsupportedVideo: () => {},
            displayClipboardModal: () => {},
            suppressContextMenu: () => {},
        };
    }
}

/**
 * Convenience factory for Blazor JS interop modules.
 */
export async function createMspPlayer(
    container: HTMLElement,
    options: MspPlayerOptions = {},
): Promise<MspRufflePlayer> {
    const player = new MspRufflePlayer(container, options);
    await player.initialize();
    return player;
}
