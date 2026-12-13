/**
 * Pluggable per-instance URL/fetch policy hooks for Ruffle's `WebNavigatorBackend`.
 *
 * Returning a `Response` (or `Promise<Response>`) satisfies the request directly;
 * returning `null` or `undefined` falls through to the next policy or default `fetch()`.
 * Throwing an `Error` or rejecting cancels the fetch and surfaces an IO error to AS3.
 */
export type FetchHandler = (
    request: Request,
) => Response | Promise<Response | null | undefined> | null | undefined;

export interface CorsReadOnlyPolicyOptions {
    /**
     * Exact hostnames allowed (case-insensitive). Prefix an entry with `.` (e.g. `.mspcdn.com`)
     * to allow all subdomains of that domain.
     */
    allowedHosts: Iterable<string>;
    /**
     * Allowed URL protocols. Defaults to `["https:"]`.
     */
    allowedSchemes?: Iterable<string>;
    /**
     * Fetch mode applied to allowed requests. Defaults to `"cors"`.
     */
    mode?: RequestMode;
    /**
     * Credentials policy applied to allowed requests. Defaults to `"omit"`.
     */
    credentials?: RequestCredentials;
    /**
     * Optional underlying fetch implementation (defaults to `globalThis.fetch`).
     */
    fetchImpl?: typeof fetch;
}

function matchesHost(hostname: string, patterns: string[]): boolean {
    const normalized = hostname.toLowerCase();
    for (const pattern of patterns) {
        if (pattern.startsWith(".")) {
            if (
                normalized.endsWith(pattern) &&
                normalized.length > pattern.length
            ) {
                return true;
            }
        } else if (normalized === pattern) {
            return true;
        }
    }
    return false;
}

/**
 * Builds a strict read-only CORS allowlist fetch policy suitable for Moderation viewers.
 * Blocks all non-GET/HEAD requests and any URL outside the configured scheme/host allowlist.
 */
export function createCorsReadOnlyFetchPolicy(
    options: CorsReadOnlyPolicyOptions,
): FetchHandler {
    const hostPatterns = Array.from(options.allowedHosts, (h) =>
        h.toLowerCase(),
    );
    const allowedSchemes = new Set(
        Array.from(options.allowedSchemes ?? ["https:"], (s) =>
            s.toLowerCase(),
        ),
    );
    const mode = options.mode ?? "cors";
    const credentials = options.credentials ?? "omit";
    const fetchImpl = options.fetchImpl ?? ((...args) => fetch(...args));

    return (request: Request): Promise<Response> => {
        const method = request.method.toUpperCase();
        if (method !== "GET" && method !== "HEAD") {
            throw new Error(
                `Blocked non-read-only fetch method "${method}" for ${request.url}`,
            );
        }

        let parsed: URL;
        try {
            parsed = new URL(request.url);
        } catch {
            throw new Error(`Blocked invalid URL: ${request.url}`);
        }

        if (!allowedSchemes.has(parsed.protocol.toLowerCase())) {
            throw new Error(
                `Blocked disallowed URL scheme "${parsed.protocol}" for ${request.url}`,
            );
        }

        if (!matchesHost(parsed.hostname, hostPatterns)) {
            throw new Error(
                `Blocked disallowed host "${parsed.hostname}" for ${request.url}`,
            );
        }

        return fetchImpl(parsed.toString(), {
            method,
            mode,
            credentials,
            cache: "default",
        });
    };
}

export interface OverlayAsset {
    bytes: Uint8Array | ArrayBuffer;
    contentType?: string;
    status?: number;
    headers?: Record<string, string>;
}

export type OverlayResolver = (
    url: string,
    request: Request,
) => OverlayAsset | Promise<OverlayAsset | null | undefined> | null | undefined;

/**
 * Builds an in-memory / IndexedDB overlay fetch policy (e.g. Game Tools `previewPut`).
 * Returns a synthetic `Response` when the resolver matches a URL, or `null` to fall through.
 */
export function createOverlayFetchPolicy(
    resolver: OverlayResolver,
): FetchHandler {
    return async (request: Request): Promise<Response | null> => {
        const asset = await resolver(request.url, request);
        if (!asset) {
            return null;
        }
        const headers = new Headers(asset.headers);
        if (asset.contentType && !headers.has("Content-Type")) {
            headers.set("Content-Type", asset.contentType);
        }
        const rawBytes =
            asset.bytes instanceof Uint8Array
                ? new Uint8Array(asset.bytes)
                : new Uint8Array(asset.bytes);
        return new Response(rawBytes, {
            status: asset.status ?? 200,
            headers,
        });
    };
}

/**
 * Chains multiple fetch policies in order. The first policy to return a `Response` wins;
 * returning `null`/`undefined` delegates to the next policy (or browser `fetch()` if none match).
 */
export function composeFetchPolicies(
    ...handlers: (FetchHandler | null | undefined)[]
): FetchHandler {
    const active = handlers.filter((h): h is FetchHandler => Boolean(h));
    return async (request: Request): Promise<Response | null> => {
        for (const handler of active) {
            const response = await handler(request);
            if (response !== null && response !== undefined) {
                return response;
            }
        }
        return null;
    };
}
