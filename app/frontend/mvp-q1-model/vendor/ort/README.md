# Vendored onnxruntime-web

- Package: `onnxruntime-web` 1.31.1 (the version pinned in `model/web/package-lock.json` on `feat/q1-cnn-classifier`)
- Source: https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz
- Integrity (matches the lockfile): `sha512-5GeH+bWQ+HxM10z7erGlsWqryrwMbSvm/1tkIsKTT48g0fI19VXVVC435t4t7VsPdSQeS7NmuZPXrQ73k82URw==`
- Files: `dist/ort.wasm.bundle.min.mjs` and `dist/ort-wasm-simd-threaded.wasm` (the WebAssembly-only build; the Q1 crisis model needs no WebGPU/WebGL)
- License: MIT, Copyright (c) Microsoft Corporation

Served from the site itself so the page loads no third-party script (AGENT.md rule 5).
