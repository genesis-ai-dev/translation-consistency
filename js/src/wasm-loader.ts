import wasmInit, * as wasmModule from "./wasm/fast_iso_wasm.js";

export type WasmInitInput =
  | RequestInfo
  | URL
  | Response
  | BufferSource
  | WebAssembly.Module;

let initPromise: Promise<typeof wasmModule> | null = null;

/**
 * Initialize the FastIso WebAssembly module.
 *
 * - In **Browser / Web Workers / Vite / Webpack**: automatically loads the bundled `.wasm` asset.
 * - In **Node.js**: automatically reads the bundled `.wasm` file from disk.
 * - In **Cloudflare Workers / custom runtimes**: pass the imported `WebAssembly.Module` or bytes directly:
 *   `import wasm from "@frontierrnd/translation-consistency/wasm"; await initWasm(wasm);`
 */
export function initWasm(input?: WasmInitInput): Promise<typeof wasmModule> {
  if (initPromise) return initPromise;
  initPromise = (async () => {
    if (input !== undefined) {
      await wasmInit({ module_or_path: input });
      return wasmModule;
    }
    const proc = (globalThis as { process?: { versions?: { node?: string } } }).process;
    const isNode = typeof proc?.versions?.node === "string";

    if (isNode) {
      // Dynamic specifier prevents browser/edge bundlers (Vite/esbuild) from trying to resolve node:fs.
      const fsMod = "node:fs/promises";
      const fs = (await import(/* @vite-ignore */ fsMod)) as {
        readFile: (url: URL) => Promise<Uint8Array>;
      };
      const wasmUrl = new URL("./wasm/fast_iso_wasm_bg.wasm", import.meta.url);
      const bytes = await fs.readFile(wasmUrl);
      await wasmInit({ module_or_path: bytes });
      return wasmModule;
    }

    await wasmInit();
    return wasmModule;
  })().catch((err) => {
    initPromise = null;
    throw err;
  });
  return initPromise;
}
