// js/gpu/webgpu-engine.js
class WebGPUEngine {
    // Fetched WGSL source is plain text and does not depend on the GPUDevice, so
    // it is cached at class level and survives across engine instances (i.e.
    // across indexing runs). The compiled GPUShaderModule and GPUComputePipeline
    // ARE bound to a specific device, so those live on the instance below.
    static _shaderTextCache = new Map();   // url -> Promise<string>
    // Resolved WGSL text, kept so createPipeline can read the kernel's declared
    // @workgroup_size (see parseWorkgroupSize and the check in _runSolver).
    static _shaderSourceCache = new Map(); // url -> string

    constructor() {
        this.device = null;
        this.adapter = null; 
        this.shaderModule = null;
        this.pipeline = null;
        this.bindGroupLayout = null; // Store explicit layout

        this._moduleCache = new Map();   // url -> GPUShaderModule
        this._pipelineCache = new Map(); // `${url}::${entryPoint}` -> GPUComputePipeline
        // `${url}::${entryPoint}` -> {x,y,z} declared by that kernel, or null.
        // Keyed like the pipelines, so a run reads the geometry of ITS kernel
        // and not whichever one createPipeline was last called for.
        this._workgroupSizeCache = new Map();
        this._currentShaderUrl = null;   // set by loadShader, read by createPipeline
        this.pipelineWorkgroupSize = null; // {x,y,z} declared by the current pipeline's kernel, or null

        // Initialised HERE, not in init(). _runSolver gates on this flag, and an
        // engine whose init() threw (or was never called) used to leave it
        // `undefined` -- falsy -- so the guard passed and the run failed later
        // with an opaque validation error instead of the clear message below.
        this.deviceLost = false;
        this.destroyed = false;

        // Optional callback, assigned by the host app, invoked once if the GPU
        // device is lost. Without it a driver reset / TDR / tab suspension is
        // only visible in the console: the UI just watches the run quietly fail.
        this.onDeviceLost = null;

        // First uncaptured GPU error since the last run started. WebGPU reports
        // validation/OOM failures asynchronously and never throws for them, so
        // without this a broken dispatch looks like a run that found nothing.
        // _runSolver checks it at every sync point.
        this.uncapturedError = null;
    }

    // 1. Initialize WebGPU
    async init() {
        if (!navigator.gpu) {
            throw new Error("WebGPU not supported on this browser.");
        }
        // Ask for the discrete GPU on dual-GPU machines; fall back to whatever
        // the browser offers when that request is not honoured.
        this.adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })
                    || await navigator.gpu.requestAdapter();
        if (!this.adapter) {
            throw new Error("No compatible GPUAdapter found.");
        }
        this.device = await this.adapter.requestDevice({
            requiredLimits: {
                maxBufferSize: this.adapter.limits.maxBufferSize,
                maxStorageBufferBindingSize: this.adapter.limits.maxStorageBufferBindingSize,
                maxStorageBuffersPerShaderStage: this.adapter.limits.maxStorageBuffersPerShaderStage
            }
        });

        // Without this a lost device (driver reset, TDR, tab suspended) surfaces
        // as a wall of GPU validation errors from stale cached pipelines rather
        // than one clear message. The cached modules/pipelines belong to THIS
        // device, so they have to go with it.
        this.deviceLost = false;
        this.device.addEventListener('uncapturederror', (event) => {
            const err = event && event.error;
            const msg = (err && err.message) || String(err || 'unknown GPU error');
            if (!this.uncapturedError) this.uncapturedError = msg;
            console.error('WebGPU uncaptured error:', msg);
        });
        this.device.lost.then((info) => {
            this.deviceLost = true;
            this._moduleCache.clear();
            this._pipelineCache.clear();
            this._workgroupSizeCache.clear();
            this.bindGroupLayout = null;
            this.shaderModule = null;
            this.pipeline = null;
            console.error(`WebGPU device lost (${info.reason}): ${info.message}`);
            // 'destroyed' is the reason reported when WE called device.destroy(),
            // which is a normal teardown, not a fault. Only escalate real losses.
            if (info.reason !== 'destroyed' && typeof this.onDeviceLost === 'function') {
                try { this.onDeviceLost(info); } catch (_) {}
            }
        });

        return true;
    }

    // Explicit teardown. The host app previously constructed a fresh
    // WebGPUEngine (and therefore a fresh GPUDevice) on every indexing run and
    // never released the old one, so devices and their buffers accumulated for
    // the lifetime of the page. Callers should either reuse one engine or call
    // this before dropping the reference.
    destroy() {
        if (this.destroyed) return;
        this.destroyed = true;
        this._moduleCache.clear();
        this._pipelineCache.clear();
        this._workgroupSizeCache.clear();
        this.bindGroupLayout = null;
        this.shaderModule = null;
        this.pipeline = null;
        this.onDeviceLost = null;
        if (this.device) {
            try { this.device.destroy(); } catch (err) {
                console.warn('GPUDevice.destroy() failed:', err && err.message);
            }
        }
        this.device = null;
        this.adapter = null;
    }

    // True when this engine can still be used for a run.
    isUsable() {
        return !!this.device && !this.deviceLost && !this.destroyed;
    }

    // 2. Load the WGSL Shader
    //
    // The WGSL never changes at runtime, so both the network fetch and the
    // compile are cached. Previously every indexing run re-fetched and
    // re-compiled the shader before dispatching any work.
    //
    // Returns the module. Everything after this reads the module and the WGSL
    // source BY URL (see createPipeline), not from this.shaderModule: a run
    // stopped while its first loadShader was still fetching used to resume
    // later and set this.shaderModule under the NEXT run, which then built its
    // pipeline from the wrong shader. this.shaderModule / _currentShaderUrl are
    // still set, for callers that pass no url to createPipeline.
    async loadShader(url) {
        this._currentShaderUrl = url;

        // Already compiled on THIS device? Nothing to do.
        const cachedModule = this._moduleCache.get(url);
        if (cachedModule) {
            this.shaderModule = cachedModule;
            return cachedModule;
        }

        // Cache the in-flight promise, not just the result, so two concurrent
        // callers for the same url share one request instead of racing.
        let textPromise = WebGPUEngine._shaderTextCache.get(url);
        if (!textPromise) {
            textPromise = fetch(url).then(response => {
                // A 404 from a dev server returns an HTML error page with status
                // 200-ish handling downstream; without this check that HTML was
                // passed to createShaderModule and surfaced as a baffling WGSL
                // syntax error instead of "file not found".
                if (!response.ok) {
                    throw new Error(`Failed to load shader ${url}: HTTP ${response.status}`);
                }
                return response.text();
            });
            WebGPUEngine._shaderTextCache.set(url, textPromise);
        }

        let shaderCode;
        try {
            shaderCode = await textPromise;
        } catch (err) {
            // Don't cache a failure permanently; let the next attempt retry.
            WebGPUEngine._shaderTextCache.delete(url);
            throw err;
        }

        WebGPUEngine._shaderSourceCache.set(url, shaderCode);
        const module = this.device.createShaderModule({ code: shaderCode });

        // A WGSL error does not throw: createShaderModule returns an invalid
        // module, every later call that uses it fails validation, and the run
        // ends with "no solutions". Read the compiler messages and fail loudly.
        if (typeof module.getCompilationInfo === 'function') {
            const info = await module.getCompilationInfo();
            const errors = info.messages.filter(m => m.type === 'error');
            if (errors.length) {
                const shown = errors.slice(0, 5)
                    .map(m => `  line ${m.lineNum}:${m.linePos} ${m.message}`).join('\n');
                throw new Error(`Shader ${url} failed to compile:\n${shown}`);
            }
        }
        this._moduleCache.set(url, module);
        // Only the LATEST loadShader call names the current shader. An older
        // call that finishes late (a stopped run) must not take it back.
        if (this._currentShaderUrl === url) this.shaderModule = module;
        return module;
    }

    // Reads the @workgroup_size that WGSL `src` declares for `entryPoint`,
    // resolving `const NAME: u32 = Nu;` identifiers. Returns {x, y, z}, or null
    // whenever the text cannot be read with confidence -- null skips the check
    // in _runSolver rather than blocking a run on a parsing quirk.
    static parseWorkgroupSize(src, entryPoint) {
        try {
            if (typeof src !== 'string' || !/^\w+$/.test(entryPoint)) return null;
            const code = src.replace(/\/\*[\s\S]*?\*\//g, '').replace(/\/\/[^\n]*/g, '');
            const fnAt = code.search(new RegExp(`\\bfn\\s+${entryPoint}\\s*\\(`));
            if (fnAt < 0) return null;
            const attrs = [...code.slice(0, fnAt).matchAll(/@workgroup_size\s*\(([^)]*)\)/g)];
            if (!attrs.length) return null;
            const resolve = (tok) => {
                tok = tok.trim();
                const lit = /^(\d+)[ui]?$/.exec(tok);
                if (lit) return Number(lit[1]);
                if (!/^[A-Za-z_]\w*$/.test(tok)) return NaN;
                const m = new RegExp(`\\bconst\\s+${tok}\\s*(?::\\s*[ui]32\\s*)?=\\s*(\\d+)[ui]?\\s*;`).exec(code);
                return m ? Number(m[1]) : NaN;
            };
            const [x, y = 1, z = 1] = attrs[attrs.length - 1][1].split(',').map(resolve);
            return [x, y, z].every(Number.isInteger) ? { x, y, z } : null;
        } catch (_) {
            return null;
        }
    }

    // 3. Create Explicit Bind Group Layout (Fixes "Binding not present" error)
    createBindGroupLayout() {
        // The layout is identical for every system/shader, so build it once per
        // device rather than on every createPipeline call.
        if (this.bindGroupLayout) return this.bindGroupLayout;
        // Define the layout manually rather than relying on layout: 'auto'
        this.bindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }, // q_obs
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }, // hkl_basis
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }, // peak_combos
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }, // binomial_table
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },           // solution_counter (RW)
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },           // results_list (RW)
                { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },           // config
                { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } }  // q_tolerances
            ]
            // debug_counter and debug_log (formerly 7 and 8) are gone; q_tolerances
            // moved 9 -> 7. Nothing ever wrote debug_log on the hot path and nothing
            // read it back, but they still counted toward maxStorageBuffersPerShaderStage,
            // whose WebGPU DEFAULT is 8. This layout used to need 9 storage buffers, so
            // createComputePipeline failed outright on any adapter reporting exactly 8 --
            // common on integrated and mobile GPUs. It now needs 7.
        });
        return this.bindGroupLayout;
    }

    // 4. Create the compute pipeline with Explicit Layout
    //
    // Async on purpose: createComputePipelineAsync REJECTS on a pipeline error
    // (bad entry point, layout mismatch, resource limits), where the sync form
    // hands back an invalid pipeline and the failure only surfaces later as a
    // console-only validation error. Callers must await it.
    //
    // `url` names the shader explicitly (js/indexing/run.js passes it); the
    // module and the WGSL source are then looked up by url, so a stale run
    // finishing its own loadShader late cannot swap the module underneath.
    // Without a url, the last loadShader's shader is used, as before.
    async createPipeline(entryPoint = "main", url = this._currentShaderUrl) {
        const cacheKey = `${url}::${entryPoint}`;
        // Record what the kernel declares, for the dispatch-geometry check in
        // _runSolver. One regex pass over the WGSL; runs on cache hits too.
        const workgroupSize = WebGPUEngine.parseWorkgroupSize(
            WebGPUEngine._shaderSourceCache.get(url), entryPoint);
        this._workgroupSizeCache.set(cacheKey, workgroupSize);
        this.pipelineWorkgroupSize = workgroupSize;

        // Reuse a previously-built pipeline for this (shader, entryPoint) pair.
        // Pipeline compilation is one of the most expensive WebGPU calls, and
        // both the shader url and entry point are fixed per crystal system.
        const cachedPipeline = this._pipelineCache.get(cacheKey);
        if (cachedPipeline) {
            this.pipeline = cachedPipeline;
            return cachedPipeline;
        }

        const module = this._moduleCache.get(url) ||
            (url === this._currentShaderUrl ? this.shaderModule : null);
        if (!module) throw new Error(`Shader ${url} is not loaded; call loadShader first.`);

        this.createBindGroupLayout(); // Ensure layout exists

        const pipelineLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.bindGroupLayout]
        });
        const descriptor = {
            layout: pipelineLayout, // Use explicit layout instead of 'auto'
            compute: {
                module,
                entryPoint: entryPoint,
            },
        };

        let pipeline;
        if (typeof this.device.createComputePipelineAsync === 'function') {
            try {
                pipeline = await this.device.createComputePipelineAsync(descriptor);
            } catch (err) {
                throw new Error(`Compute pipeline '${entryPoint}' could not be created: ${err.message || err}`);
            }
        } else {
            pipeline = this.device.createComputePipeline(descriptor);
        }
        this._pipelineCache.set(cacheKey, pipeline);
        this.pipeline = pipeline;
        return pipeline;
    }

    // 5. Helper to create a buffer and write data to it
    createBuffer(data, usage) {
        // 4-byte alignment padding if needed (though TypedArrays usually handle this)
        const buffer = this.device.createBuffer({
            size: Math.ceil(data.byteLength / 4) * 4, 
            usage: usage | GPUBufferUsage.COPY_DST,
            mappedAtCreation: true,
        });
        
        // Copy data into mapped range
        if(data instanceof Float32Array) new Float32Array(buffer.getMappedRange()).set(data);
        else if(data instanceof Uint32Array) new Uint32Array(buffer.getMappedRange()).set(data);
        else {
            // Honour the view's own window. new Uint8Array(data.buffer) copied the
            // WHOLE backing store from byte 0, so a subarray -- or any view into a
            // larger ArrayBuffer -- wrote the wrong bytes, or threw a RangeError
            // when the backing store is bigger than this buffer. A bare
            // ArrayBuffer has no .buffer at all and used to copy nothing.
            const bytes = ArrayBuffer.isView(data)
                ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
                : new Uint8Array(data);
            new Uint8Array(buffer.getMappedRange()).set(bytes);
        }
        
        buffer.unmap();
        return buffer;
    }

    // 6. Helper for Read/Storage buffers
    createReadBuffer(size) {
        return this.device.createBuffer({
            size: Math.ceil(size / 4) * 4,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
    }

    createStorageBuffer(size) {
        return this.device.createBuffer({
            size: Math.ceil(size / 4) * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
    }

    // --- Binomial Generator ---
    generateBinomialTable(n, k) {
        const stride = k + 1;
        const table = new Uint32Array((n + 1) * stride);
        const bigTable = new BigUint64Array((n + 1) * stride);

        for (let i = 0; i <= n; i++) {
            bigTable[i * stride + 0] = 1n; 
            if (i <= k) bigTable[i * stride + i] = 1n; 
            
            for (let j = 1; j < i && j <= k; j++) {
                 const val = bigTable[(i - 1) * stride + (j - 1)] + bigTable[(i - 1) * stride + j];
                 bigTable[i * stride + j] = val;
            }
        }

        let overflow = false;
        for (let i = 0; i < table.length; i++) {
            if (bigTable[i] > 4294967295n) { overflow = true; table[i] = 4294967295; }
            else table[i] = Number(bigTable[i]);
        }
        if (overflow) {
            // The shader is u32 end to end and UNRANKS combinations from this
            // table. A single clamped entry silently corrupts every hkl triplet
            // it decodes and truncates totalHklCombos, so the run returns wrong
            // cells with no error anywhere. Fail loudly instead.
            throw new Error(
                `Binomial table overflows u32 for n=${n}, k=${k} (C(n,k) > 2^32-1). ` +
                `Reduce the HKL basis size for this system.`);
        }
        return table;
    }

    // --- Cooperative yield -------------------------------------------------
    //
    // The chunk loop has to hand control back to the event loop so the progress
    // bar repaints and the Stop button stays responsive. It used to do that with
    // `await new Promise(r => setTimeout(r, 0))`.
    //
    // That is a trap: browsers clamp setTimeout to ~4 ms once the nesting level
    // exceeds 5, and an async loop that re-arms a timer from inside a timer
    // callback hits that immediately. A 2000-chunk run therefore spent ~8
    // seconds asleep doing nothing, and a run with many chunks spent most of its
    // wall time in the clamp rather than on the GPU.
    //
    // A MessageChannel post is a macrotask like setTimeout but is NOT clamped,
    // so it yields to rendering and input at a fraction of the cost.
    static _yieldChannel = null;

    static yieldToEventLoop() {
        if (typeof MessageChannel === 'undefined') {
            return new Promise(r => setTimeout(r, 0));
        }
        if (!WebGPUEngine._yieldChannel) {
            WebGPUEngine._yieldChannel = new MessageChannel();
            WebGPUEngine._yieldChannel.port1.start();
        }
        const ch = WebGPUEngine._yieldChannel;
        return new Promise(resolve => {
            const onMsg = () => { ch.port1.removeEventListener('message', onMsg); resolve(); };
            ch.port1.addEventListener('message', onMsg);
            ch.port2.postMessage(0);
        });
    }

    // Host-side check of one cell read back from the GPU. It used to test only
    // `a`, so a NaN or out-of-range b, c or angle reached CPU refinement. The
    // fields a system does not have (b and c for cubic, the angles below
    // triclinic) are absent and skipped; every field present must be finite,
    // the axes inside [minAxis, maxAxis] and the angles strictly in (0, 180).
    static cellPassesPrefilter(cell, minAxis, maxAxis) {
        if (!cell) return false;
        // The shaders compare in f32 against f32 copies of the limits, and the
        // cells read back are f32: compare against the same rounded limits, so
        // a cell the shader kept at the boundary is not dropped here.
        const lo = Math.fround(minAxis), hi = Math.fround(maxAxis);
        for (const key of ['a', 'b', 'c']) {
            if (key !== 'a' && cell[key] === undefined) continue;
            const v = cell[key];
            if (!(v >= lo && v <= hi)) return false;
        }
        for (const key of ['alpha', 'beta', 'gamma']) {
            if (cell[key] === undefined) continue;
            const v = cell[key];
            if (!(v > 0 && v < 180)) return false;
        }
        return true;
    }

    // How often to yield. Yielding on every chunk is wasteful when chunks are
    // short; ~16 ms is one display frame, which is as often as a repaint can
    // possibly matter.
    static YIELD_INTERVAL_MS = BRUTUS_LIMITS.gpu.yieldIntervalMs;

    // How many chunk dispatches to queue before stalling for a counter readback.
    // Each sync point costs a full CPU<->GPU round trip (onSubmittedWorkDone +
    // mapAsync), which used to be paid once per chunk. Larger values amortise
    // that further but delay the max_solutions early-out and coarsen the
    // candidate count in the status line; 8 keeps both within a frame or two.
    static CHUNKS_PER_SYNC = BRUTUS_LIMITS.gpu.chunksPerSync;

    // === Unified Solver (replaces runOrthoSolver / runMonoclinicSolver / runTriclinicSolver) ===
    //
    // Per-system configuration table. Each entry describes the differences between the three
    // previously-near-identical solver methods. `parseCell` reads one cell from the flat
    // f32 array returned by the GPU and produces the JS object the refinement path expects.
    //
    // Previously these three methods were ~100 lines each with ~5 small differences. Now
    // they are thin wrappers around `_runSolver(cfg, ...)`.
    //
    // The three high-symmetry systems (9 Oct 2026) share one module,
    // shaders/highsym_solver.wgsl, through three entry points. Their result
    // struct is 4 f32 (a, c, 0, 0). R lattices are found by the hexagonal
    // search, in hexagonal axes, as everywhere else in the program.
    static SYSTEM_CONFIGS = {
        cubic: {
            K: 1,
            structFloats: 4,                // (a, a, 0, 0)
            hklFloats: 4,                   // hkl_basis: vec4(h^2+k^2+l^2, 0, 0, 0)
            peakComboStride: 1,
            workgroupX: 8,
            workgroupY: 8,
            maxThreadsPerDispatch: BRUTUS_LIMITS.gpu.threadsPerDispatch,
            systemName: 'cubic',
            parseCell: (r, off) => ({ a: r[off+0], system: 'cubic' }),
        },
        tetragonal: {
            K: 2,
            structFloats: 4,                // (a, c, 0, 0)
            hklFloats: 4,                   // hkl_basis: vec4(h^2+k^2, l^2, 0, 0)
            peakComboStride: 2,
            workgroupX: 8,
            workgroupY: 8,
            maxThreadsPerDispatch: BRUTUS_LIMITS.gpu.threadsPerDispatch,
            systemName: 'tetragonal',
            parseCell: (r, off) => ({ a: r[off+0], c: r[off+1], system: 'tetragonal' }),
        },
        hexagonal: {
            K: 2,
            structFloats: 4,                // (a, c, 0, 0)
            hklFloats: 4,                   // hkl_basis: vec4(h^2+hk+k^2, l^2, 0, 0)
            peakComboStride: 2,
            workgroupX: 8,
            workgroupY: 8,
            maxThreadsPerDispatch: BRUTUS_LIMITS.gpu.threadsPerDispatch,
            systemName: 'hexagonal',
            parseCell: (r, off) => ({ a: r[off+0], c: r[off+1], system: 'hexagonal' }),
        },
        orthorhombic: {
            K: 3,
            structFloats: 4,                // 4 f32 per cell (a, b, c, pad) = 16 bytes
            hklFloats: 4,                   // hkl_basis: vec4(h^2, k^2, l^2, 0)
            peakComboStride: 3,
            workgroupX: 8,
            workgroupY: 8,
            maxThreadsPerDispatch: BRUTUS_LIMITS.gpu.threadsPerDispatch,
            systemName: 'orthorhombic',
            parseCell: (r, off) => ({ a: r[off+0], b: r[off+1], c: r[off+2], system: 'orthorhombic' }),
        },
        monoclinic: {
            K: 4,
            structFloats: 4,                // 4 f32 per cell (a, b, c, beta) = 16 bytes
            hklFloats: 4,                   // hkl_basis: vec4(h^2, k^2, l^2, h*l)
            peakComboStride: 4,
            workgroupX: 8,
            workgroupY: 8,
            maxThreadsPerDispatch: BRUTUS_LIMITS.gpu.threadsPerDispatch,
            systemName: 'monoclinic',
            parseCell: (r, off) => ({ a: r[off+0], b: r[off+1], c: r[off+2], beta: r[off+3], system: 'monoclinic' }),
        },
        triclinic: {
            K: 6,
            structFloats: 8,                // 8 f32 per cell (a,b,c,alpha,beta,gamma,pad,pad) = 32 bytes
            hklFloats: 8,                   // hkl_basis: vec4(h^2,k^2,l^2,k*l) + vec4(h*l,h*k,0,0)
            peakComboStride: 6,
            workgroupX: 8,                  // Must match triclinic_solver.wgsl @workgroup_size.
            workgroupY: 8,                  // Was 4 x 4 = 16 lanes: half/quarter of each SIMD group idle.
            maxThreadsPerDispatch: BRUTUS_LIMITS.gpu.triclinicThreadsPerDispatch,  // Triclinic: TDR protection
            systemName: 'triclinic',
            parseCell: (r, off) => ({
                a: r[off+0], b: r[off+1], c: r[off+2],
                alpha: r[off+3], beta: r[off+4], gamma: r[off+5],
                system: 'triclinic',
            }),
        },
    };

    async _runSolver(cfg, qObsArray, hklBasisArray, peakCombos, hklCombos, qTolerancesArray,
                     progressCallback, stopSignal, baseParams, onIntermediateResults = null) {
        if (this.deviceLost) throw new Error("WebGPU device was lost; reload the page to restart the GPU engine.");
        // The kernel this run asked for, by (shader url, entry point), when the
        // caller names it -- js/indexing/run.js does, through baseParams like
        // hklPacking. this.pipeline is only "the last one created", which a
        // stopped run's late createPipeline could still overwrite between the
        // next run's createPipeline and this call.
        const pipelineKey = (baseParams && baseParams.shaderUrl && baseParams.entryPoint)
            ? `${baseParams.shaderUrl}::${baseParams.entryPoint}` : null;
        const pipeline = pipelineKey ? this._pipelineCache.get(pipelineKey) : this.pipeline;
        if (!pipeline) throw new Error(`Pipeline not created${pipelineKey ? ` for ${pipelineKey}` : ''}.`);

        // The dispatch arithmetic below (workgroupsX, hklsPerChunk) assumes the
        // kernel's @workgroup_size is cfg.workgroupX x cfg.workgroupY. If a .wgsl
        // file and this one ever disagree -- an edit to one but not the other, or
        // a stale cached shader after a deploy -- part of the search space is
        // silently never dispatched. Refuse to run instead.
        const wg = pipelineKey ? this._workgroupSizeCache.get(pipelineKey) : this.pipelineWorkgroupSize;
        if (wg && (wg.x !== cfg.workgroupX || wg.y !== cfg.workgroupY || wg.z !== 1)) {
            throw new Error(
                `${cfg.systemName}: the shader declares @workgroup_size(${wg.x}, ${wg.y}, ${wg.z}) ` +
                `but webgpu-engine.js dispatches for ${cfg.workgroupX} x ${cfg.workgroupY}. ` +
                `The two files are out of sync -- hard-reload, or bump ?v= in index.html.`);
        }

        const K_VALUE = cfg.K;

        // Packing invariants. hkl_basis now holds PRECOMPUTED hkl products, not
        // raw indices: `cfg.hklFloats` f32 per reflection (4 for ortho/mono,
        // 8 for triclinic — see HKL_PACKERS in js/indexing/run.js and the binding
        // comments in the shaders). peak_combos is `peakComboStride` u32 per
        // combo. If either array is ever built with a length that isn't a whole
        // number of records, n_hkls / numPeakCombos silently go fractional and
        // mis-size the combinadic space and dispatch — no throw, just wrong
        // results. Fail loud and early instead.
        const hklFloats = cfg.hklFloats;
        if (hklBasisArray.length % hklFloats !== 0) {
            throw new Error(`hklBasisArray length ${hklBasisArray.length} is not a multiple of ${hklFloats} for system ${cfg.systemName}.`);
        }
        // The shaders read PRECOMPUTED PRODUCTS, not raw indices. For ortho and
        // mono both forms have the same 4-float stride, so sending the raw
        // [h,k,l,pad] form is invisible to every check above: the dispatch
        // succeeds, every candidate cell is nonsense, the FoM rejects all of
        // them, and the run reports no solutions with no error anywhere. That
        // is not a hypothetical -- it is what happens when js/indexing/run.js and this
        // file drift apart. buildHklBasis stamps what it produced; refuse
        // anything else.
        if (baseParams.hklPacking !== 'products/v1') {
            throw new Error(
                `hkl basis packing mismatch: expected 'products/v1', got ` +
                `${baseParams.hklPacking === undefined ? 'nothing' : `'${baseParams.hklPacking}'`}. ` +
                `buildHklBasis() (js/indexing/run.js) and webgpu-engine.js are out of sync — ` +
                `the shaders need precomputed hkl products, not raw indices.`);
        }
        if (peakCombos.length % cfg.peakComboStride !== 0) {
            throw new Error(`peakCombos length ${peakCombos.length} is not a multiple of stride ${cfg.peakComboStride} for system ${cfg.systemName}.`);
        }

        // Everything from here to the allocations is plain arithmetic and
        // validation. It runs BEFORE any GPU buffer exists, so a rejected
        // configuration (u32 overflow, X-dimension limit, oversized candidate
        // buffer) can no longer leave buffers behind.
        // Two counts, which differ only for the high-symmetry systems:
        //   n_hkls    reflections in the buffer = the list the FoM scores
        //             against (config n_hkl_for_fom);
        //   n_search  the leading part of it whose K-combinations are
        //             enumerated (config n_basis_total).
        // baseParams.n_hkl_search rides in baseParams, like hklPacking, so the
        // positional argument list is unchanged. Absent -> the whole buffer,
        // which is exactly the previous behaviour.
        const n_hkls = hklBasisArray.length / hklFloats;
        const n_search = (Number.isInteger(baseParams.n_hkl_search) && baseParams.n_hkl_search > 0)
            ? baseParams.n_hkl_search : n_hkls;
        if (n_search > n_hkls) {
            throw new Error(`${cfg.systemName}: search basis (${n_search}) is larger than the ` +
                            `uploaded hkl list (${n_hkls}).`);
        }
        if (n_search < K_VALUE) {
            throw new Error(`${cfg.systemName}: a ${K_VALUE}-reflection solve needs at least ` +
                            `${K_VALUE} basis reflections, got ${n_search}.`);
        }
        const binomialData = this.generateBinomialTable(n_search, K_VALUE);
        const totalHklCombos = binomialData[n_search * (K_VALUE + 1) + K_VALUE];

        const maxSolutions = baseParams.max_solutions || BRUTUS_LIMITS.gpu.defaultCandidates;
        const solutionStructSize = cfg.structFloats * 4; // bytes per cell
        const resultsBytes = maxSolutions * solutionStructSize;
        const devLimits = this.device.limits || {};
        const maxBindingBytes = Math.min(devLimits.maxStorageBufferBindingSize || Infinity,
                                         devLimits.maxBufferSize || Infinity);
        if (resultsBytes > maxBindingBytes) {
            throw new Error(
                `${cfg.systemName}: a ${maxSolutions.toLocaleString('en-US')}-cell candidate buffer needs ` +
                `${(resultsBytes / 1048576).toFixed(1)} MB, over this device's ` +
                `${(maxBindingBytes / 1048576).toFixed(0)} MB storage-binding limit. Lower "Candidates".`);
        }

        const numPeakCombos = peakCombos.length / cfg.peakComboStride;
        const maxHklPerDispatch = Math.floor(cfg.maxThreadsPerDispatch / Math.max(1, numPeakCombos));
        // floor, not ceil: rounding UP put up to (workgroupY - 1) x numPeakCombos
        // threads over the budget the watchdog guard was tuned for (1.6x at
        // triclinic Depth 9). The floor of one workgroup below is the only
        // overshoot left. estimateGpuChunks (gpu-limits.js) mirrors this line.
        let safeWorkgroupsY = Math.floor(maxHklPerDispatch / cfg.workgroupY);
        safeWorkgroupsY = Math.max(1, Math.min(safeWorkgroupsY, BRUTUS_LIMITS.gpu.workgroupsYCap));
        const hklsPerChunk = safeWorkgroupsY * cfg.workgroupY;
        // Clamp X against the device's per-dimension dispatch limit. Y is
        // already clamped to 16383 above; X never was, and it grows as
        // C(n_peaks, K): triclinic at 30 peaks is C(30,6)/8 = 74,222, well past
        // the 65,535 WebGPU default. That is a hard dispatchWorkgroups validation
        // error, not a slow run. The UI clamps "Peaks to Combine", but only this
        // code can see the device limit, so it is enforced here as well.
        // Throwing (rather than clamping) is deliberate: a clamped X would
        // silently drop peak combinations from the search.
        const maxWgPerDim = (this.device.limits &&
                             this.device.limits.maxComputeWorkgroupsPerDimension) || BRUTUS_LIMITS.gpu.defaultWorkgroupsPerDimension;
        const workgroupsX = Math.ceil(numPeakCombos / cfg.workgroupX);
        if (workgroupsX > maxWgPerDim) {
            throw new Error(
                `${cfg.systemName}: ${numPeakCombos.toLocaleString('en-US')} peak combinations need ` +
                `${workgroupsX.toLocaleString('en-US')} workgroups in X, over this device's limit of ` +
                `${maxWgPerDim.toLocaleString('en-US')}. Lower "Peaks to Combine".`);
        }
        // The shaders compute z_offset + global_id.y in u32, and the last chunk
        // reaches up to totalHklCombos + hklsPerChunk - 1. The binomial check
        // above only bounds C(n, K) itself; past 2^32 - 1 this sum wraps to a
        // small index and the padding threads re-search the start of the list.
        // Unreachable with today's caps (the smallest margin is ~3.2M against
        // at most 131,064 per chunk), so this only guards future limits.
        if (totalHklCombos + hklsPerChunk - 1 > 0xFFFFFFFF) {
            throw new Error(
                `${cfg.systemName}: ${totalHklCombos.toLocaleString('en-US')} HKL combinations plus a ` +
                `${hklsPerChunk.toLocaleString('en-US')}-wide chunk overflow the shaders' 32-bit index. ` +
                `Reduce the HKL basis.`);
        }
        const totalChunks = Math.ceil(totalHklCombos / hklsPerChunk);

        // Chunk-count blow-up guard. hklsPerChunk shrinks as numPeakCombos grows
        // (maxThreadsPerDispatch is a fixed budget), so raising "Peaks to
        // Combine" quietly multiplies the number of dispatches. Triclinic at 20
        // peaks gives C(20,6)=38760 combos -> maxHklPerDispatch=1 -> 4 hkls per
        // chunk -> ~1e9 chunks for C(123,6): a run that never ends, with no
        // error and a progress bar that looks merely slow. Report the geometry
        // so the caller can warn before committing.
        if (typeof progressCallback === 'function' && progressCallback.reportPlan) {
            try {
                progressCallback.reportPlan({
                    totalChunks, hklsPerChunk, numPeakCombos, totalHklCombos,
                    system: cfg.systemName,
                });
            } catch (_) {}
        }
        if (totalChunks > BRUTUS_LIMITS.gpu.chunkLog) {
            console.warn(
                `[WebGPUEngine] ${cfg.systemName}: ${totalChunks.toLocaleString('en-US')} dispatches ` +
                `(${hklsPerChunk} hkl/chunk x ${numPeakCombos} peak combos). This will be very slow. ` +
                `Reduce "Peaks to Combine" or "HKL Basis Size".`);
        }

        // Five vec4s: two integer groups, search parameters, physical lengths
        // and volume, then angle bounds. This layout matches every WGSL Config.
        const configBufferSize = 80;
        const configData = new ArrayBuffer(configBufferSize);
        const configViewU32 = new Uint32Array(configData);
        const configViewF32 = new Float32Array(configData);

        const targetFomCount = Math.max(BRUTUS_LIMITS.search.minGpuFomPeaks, baseParams.gpu_peaks_count || 0);
        const finalFomCount = Math.min(qObsArray.length, targetFomCount);

        configViewU32[0] = 0;                                   // z_offset (overwritten per chunk)
        // Each trial solves K peaks exactly, so those K contribute no residual,
        // and the FoM then drops the `impurity` worst ones: only
        // finalFomCount - K - impurity peaks actually test a cell. With few
        // peaks that is zero or less -- every geometrically valid cell passed
        // and the candidate buffer filled at once (triclinic, 7 peaks, 1
        // impurity). Keep at least one testing peak.
        const effectiveImpurity = Math.min(baseParams.impurity_peaks, Math.max(0, finalFomCount - K_VALUE - 1));
        if (effectiveImpurity < baseParams.impurity_peaks) {
            console.warn(`[gpu] ${cfg.systemName}: impurity allowance of the GPU filter lowered from ` +
                         `${baseParams.impurity_peaks} to ${effectiveImpurity} (${finalFomCount} peaks scored, ${K_VALUE} solved exactly).`);
        }
        configViewU32[1] = effectiveImpurity;
        configViewU32[2] = finalFomCount;
        // n_hkls, NOT hklBasisArray.length / 4: the triclinic basis is packed at
        // 8 f32 per reflection, so the old literal 4 would have told the shader
        // there were twice as many reflections as there are — a FoM loop running
        // off the end of the basis and a combinadic space sized against the
        // wrong n. Both fields are reflection COUNTS.
        configViewU32[3] = n_hkls;   // n_hkl_for_fom (whole uploaded list)
        configViewU32[4] = n_search; // n_basis_total (combinadic search basis)
        configViewU32[5] = totalHklCombos;
        configViewU32[6] = maxSolutions;                         // FIXED: use resolved maxSolutions, not raw baseParams.max_solutions
        configViewU32[7] = 0;
        configViewF32[8] = baseParams.wavelength;
        configViewF32[9] = baseParams.tth_error;
        configViewF32[10] = baseParams.max_volume;
        configViewF32[11] = baseParams.fom_threshold;
        // f_params2: physical limits, previously hard-coded inside every shader.
        // Defaults reproduce the old literals exactly, so behaviour is unchanged
        // unless the caller deliberately overrides them.
        const { minAxis, maxAxis, minVolume } = getPhysicalLimits(baseParams);
        configViewF32[12] = minAxis;
        configViewF32[13] = maxAxis;
        configViewF32[14] = minVolume;
        configViewF32[15] = BRUTUS_LIMITS.physical.maxMonoclinicBeta;
        configViewF32[16] = BRUTUS_LIMITS.physical.gpuMinTriclinicAngle;
        configViewF32[17] = BRUTUS_LIMITS.physical.gpuMaxTriclinicAngle;

        let solutionsReadCount = 0;
        let stoppedEarly = false;
        // First HKL-combination index the shaders could NOT finish because the
        // candidate buffer was full (counter slot [4], atomicMin). Every index
        // below it was searched in full, so for a truncated run the fraction
        // of the search actually done is firstIncomplete / totalHklCombos.
        let firstIncomplete = 0xFFFFFFFF;
        // End of the HKL-combination range dispatched so far. A run that stops
        // on a full buffer never dispatches the chunks after the sync point, and
        // nothing in them is marked by the shaders -- so the searched part is
        // min(firstIncomplete, dispatchedEnd), not firstIncomplete alone. (With
        // firstIncomplete alone, a buffer that filled exactly at a sync point,
        // with no thread turned away, read as 100% searched.)
        let dispatchedEnd = 0;
        let lastYield = performance.now();
        // Last counter value actually read back; used for progress on the chunks
        // that no longer stall for a readback (see CHUNKS_PER_SYNC below).
        let lastKnownSolutions = 0;
        // Run diagnostics, refreshed at every sync point. When a run finds
        // nothing these are the only evidence of WHY, so they are reported
        // whether or not the run succeeded.
        const diag = { peaksInBudget: 0, volMin: 0xFFFFFFFF, volMax: 0 };

        // GPU resources. Each buffer is registered in `owned` the moment it is
        // created and the finally block destroys exactly that list, so a throw
        // at ANY point -- during allocation included -- releases what was made.
        const owned = [];
        const own = (buffer) => { owned.push(buffer); return buffer; };
        let openErrorScopes = 0;
        this.uncapturedError = null;

        try {
            // Allocation and bind-group errors are reported asynchronously by
            // WebGPU and never throw. Scope them, so a size over the device
            // limits becomes an exception here rather than a run that quietly
            // finds nothing.
            this.device.pushErrorScope('out-of-memory'); openErrorScopes++;
            this.device.pushErrorScope('validation'); openErrorScopes++;

            const binomialBuffer = own(this.createBuffer(binomialData, GPUBufferUsage.STORAGE));
            const qObsBuffer = own(this.createBuffer(qObsArray, GPUBufferUsage.STORAGE));
            const hklBasisBuffer = own(this.createBuffer(hklBasisArray, GPUBufferUsage.STORAGE));
            const peakCombosBuffer = own(this.createBuffer(peakCombos, GPUBufferUsage.STORAGE));
            const qTolerancesBuffer = own(this.createBuffer(qTolerancesArray, GPUBufferUsage.STORAGE));

            // 32 bytes, not 4: slot 0 is the solution count as before, slots 1-3 are
            // run diagnostics (see the binding comment in the shaders). Slot 2 is an
            // atomicMin, so it must start at u32 MAX -- WebGPU zero-fills new
            // buffers, and a min seeded at 0 would stay 0 forever and report every
            // run as having produced a zero-volume cell.
            const counterBuffer = own(this.createStorageBuffer(32));
            const counterInit = new Uint32Array(8);
            counterInit[2] = 0xFFFFFFFF;
            counterInit[4] = 0xFFFFFFFF;   // slot 4 is an atomicMin as well
            this.device.queue.writeBuffer(counterBuffer, 0, counterInit);
            const resultsBuffer = own(this.createStorageBuffer(resultsBytes));
            const counterReadBuffer = own(this.createReadBuffer(32));
            const resultsReadBuffer = own(this.createReadBuffer(resultsBytes));

            const configBuffer = own(this.device.createBuffer({
                size: configBufferSize,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
            }));
            this.device.queue.writeBuffer(configBuffer, 0, configData);

            const bindGroup = this.device.createBindGroup({
                layout: this.bindGroupLayout,
                entries: [
                    { binding: 0, resource: { buffer: qObsBuffer } },
                    { binding: 1, resource: { buffer: hklBasisBuffer } },
                    { binding: 2, resource: { buffer: peakCombosBuffer } },
                    { binding: 3, resource: { buffer: binomialBuffer } },
                    { binding: 4, resource: { buffer: counterBuffer } },
                    { binding: 5, resource: { buffer: resultsBuffer } },
                    { binding: 6, resource: { buffer: configBuffer } },
                    { binding: 7, resource: { buffer: qTolerancesBuffer } },
                ],
            });

            const validationError = await this.device.popErrorScope(); openErrorScopes--;
            const memoryError = await this.device.popErrorScope(); openErrorScopes--;
            const setupError = validationError || memoryError;
            if (setupError) {
                throw new Error(`${cfg.systemName}: GPU setup failed: ${setupError.message}`);
            }

            for (let i = 0; i < totalChunks; i++) {
                if (stopSignal.stop) break;
                // Yield at most once per frame instead of once per chunk, via an
                // unclamped MessageChannel task (see yieldToEventLoop above).
                const nowMs = performance.now();
                if (nowMs - lastYield >= WebGPUEngine.YIELD_INTERVAL_MS) {
                    lastYield = nowMs;
                    await WebGPUEngine.yieldToEventLoop();
                    if (stopSignal.stop) break;
                }

                configViewU32[0] = i * hklsPerChunk;
                dispatchedEnd = Math.min(totalHklCombos, (i + 1) * hklsPerChunk);
                // Upload the complete uniform. Full writes let the driver
                // replace its backing allocation; a partial write may have to
                // wait for the preceding dispatch to release the same buffer.
                this.device.queue.writeBuffer(configBuffer, 0, configData);

                const commandEncoder = this.device.createCommandEncoder();
                const passEncoder = commandEncoder.beginComputePass();
                passEncoder.setPipeline(pipeline);
                passEncoder.setBindGroup(0, bindGroup);
                passEncoder.dispatchWorkgroups(workgroupsX, safeWorkgroupsY, 1);
                passEncoder.end();

                // Only the LAST chunk of a sync group copies the counter back.
                const isSyncChunk = ((i + 1) % WebGPUEngine.CHUNKS_PER_SYNC === 0) || (i === totalChunks - 1);
                if (isSyncChunk) {
                    // Copy only the counter. We will decide how many result bytes to
                    // copy once we know the counter value.
                    commandEncoder.copyBufferToBuffer(counterBuffer, 0, counterReadBuffer, 0, 32);
                }
                this.device.queue.submit([commandEncoder.finish()]);

                // --- Round-trip reduction -----------------------------------
                // This used to await onSubmittedWorkDone() and mapAsync() on EVERY
                // chunk, so each chunk paid a full CPU<->GPU stall (a couple of ms)
                // no matter how little work it contained. Triclinic at defaults is
                // ~2,150 chunks, i.e. several seconds of pure latency; a run that
                // trips the chunk-count warning is far worse.
                //
                // The per-chunk writeBuffer + submit pair stays exactly as it was --
                // batching several dispatches into ONE encoder would be wrong,
                // because queue.writeBuffer is ordered against SUBMITS, not against
                // encoded passes, so every pass in the batch would see the last
                // z_offset written. Only the readback is batched.
                //
                // Bounded to CHUNKS_PER_SYNC dispatches in flight, so nothing queues
                // without limit. The cost is that the max_solutions early-out and the
                // candidate count can lag by up to that many chunks, which is
                // harmless: the shader itself early-outs once the counter reaches
                // max_solutions, so the extra chunks do almost no work.
                // Progress is reported only at sync points, once the GPU has
                // confirmed the work done: a chunk merely submitted may never
                // run (Stop breaks before it), and the host counts reported
                // progress as trials searched.
                if (!isSyncChunk) continue;

                await this.device.queue.onSubmittedWorkDone();
                if (this.uncapturedError) {
                    throw new Error(`${cfg.systemName}: GPU error during the run: ${this.uncapturedError}`);
                }
                if (stopSignal.stop) break;

                // Safely map counter buffer (catching aborts if device is lost or stopped)
                try {
                    await counterReadBuffer.mapAsync(GPUMapMode.READ);
                } catch (err) {
                    if (stopSignal.stop) { stoppedEarly = true; break; }
                    throw new Error(`GPU counter readback failed: ${err.message}`);
                }

                if (stopSignal.stop) { counterReadBuffer.unmap(); break; }
                const counters = new Uint32Array(counterReadBuffer.getMappedRange());
                const numSolutions = counters[0];
                // Snapshot the diagnostics: the mapped range dies at unmap().
                diag.peaksInBudget = counters[1];
                diag.volMin = counters[2];
                diag.volMax = counters[3];
                firstIncomplete = counters[4];
                counterReadBuffer.unmap();
                lastKnownSolutions = numSolutions;

                // SMART BUFFER COPY: only copy back the cells that were actually written.
                // Previously the engine copied resultsBuffer.size bytes every chunk, which
                // means copying the entire (possibly 50k-cell) staging buffer even when only
                // a handful of new cells landed. Now we copy ceil to (countToRead * structSize).
                if (numSolutions > solutionsReadCount && solutionsReadCount < maxSolutions) {
                    const countToRead = Math.min(numSolutions, maxSolutions);

                    // DELTA COPY. The previous version copied and mapped
                    // [0, countToRead) every single chunk, so cell #1 was
                    // re-copied and re-mapped once per chunk for the rest of the
                    // run -- O(n^2) PCIe traffic, up to 1.6 MB per chunk at the
                    // default 50k-cell cap. Only the cells written since the last
                    // read are new, so copy only those.
                    //
                    // Alignment: copyBufferToBuffer needs 4-byte-aligned offsets
                    // and size; mapAsync needs an 8-byte-aligned offset and
                    // 4-byte-aligned size. solutionStructSize is 16 or 32 bytes,
                    // so every offset here is a multiple of 16 and both hold.
                    const byteOffset = solutionsReadCount * solutionStructSize;
                    const bytesToCopy = (countToRead - solutionsReadCount) * solutionStructSize;

                    const copyEncoder = this.device.createCommandEncoder();
                    copyEncoder.copyBufferToBuffer(
                        resultsBuffer, byteOffset,
                        resultsReadBuffer, byteOffset,
                        bytesToCopy);
                    this.device.queue.submit([copyEncoder.finish()]);
                    await this.device.queue.onSubmittedWorkDone();

                    try {
                        await resultsReadBuffer.mapAsync(GPUMapMode.READ, byteOffset, bytesToCopy);
                    } catch (err) {
                        if (stopSignal.stop) { stoppedEarly = true; break; }
                        throw new Error(`GPU results readback failed: ${err.message}`);
                    }

                    if (stopSignal.stop) { resultsReadBuffer.unmap(); break; }
                    // getMappedRange is relative to the buffer, and the returned
                    // ArrayBuffer starts at byteOffset -- so index from 0 here,
                    // not from solutionsReadCount.
                    const rawResults = new Float32Array(resultsReadBuffer.getMappedRange(byteOffset, bytesToCopy));
                    const newBatch = [];
                    const newCount = countToRead - solutionsReadCount;

                    for (let k = 0; k < newCount; k++) {
                        const cellObj = cfg.parseCell(rawResults, k * cfg.structFloats);
                        // Fast pre-filter on physically reasonable axis lengths.
                        // Reads the same min_axis/max_axis the shaders now get via
                        // config.f_params2, rather than a third hard-coded copy of
                        // 2.0 / 50.0. Every field, not just `a`.
                        if (WebGPUEngine.cellPassesPrefilter(cellObj, minAxis, maxAxis)) {
                            newBatch.push(cellObj);
                        }
                    }

                    resultsReadBuffer.unmap();
                    solutionsReadCount = countToRead;
                    if (onIntermediateResults && newBatch.length > 0) onIntermediateResults(newBatch);
                }

                if (progressCallback) progressCallback((i + 1) / totalChunks, Math.min(numSolutions, maxSolutions));
                // Report progress for this chunk BEFORE breaking, otherwise the
                // bar freezes short of 100% on exactly the runs that hit the cap.
                // A buffer that fills on the very last chunk without turning a
                // candidate away (firstIncomplete untouched) searched everything:
                // that is a complete run, not one "truncated at 100%".
                if (numSolutions >= maxSolutions) {
                    // >= totalHklCombos, not === 0xFFFFFFFF: padding invocations of
                    // the last chunk (HKL index past the end) also mark themselves
                    // incomplete once the buffer is full, and no real trial was lost.
                    const complete = i === totalChunks - 1 && firstIncomplete >= totalHklCombos;
                    if (!complete) stoppedEarly = true;
                    break;
                }
            }
        } finally {
            // Keep the device's error-scope stack balanced even when a throw
            // skipped the pops above; a leaked scope would swallow later errors.
            while (openErrorScopes > 0) {
                openErrorScopes--;
                this.device.popErrorScope().catch(() => {});
            }
            // Guaranteed cleanup: prevents VRAM leaks even if an error or abort occurs above
            for (const buffer of owned) {
                try { buffer.destroy(); } catch (_) { /* already gone with the device */ }
            }
        }

        // Cells are delivered incrementally through onIntermediateResults; there
        // is no accumulated list to hand back. The old `potentialCells: []` was
        // permanently empty and every caller ignored it, which is exactly the
        // kind of return value someone eventually trusts. Report counts instead.
        return {
            cellsEmitted: solutionsReadCount,
            stoppedEarly,
            // Fraction of the HKL-combination space searched completely: 1 for
            // a run that finished, firstIncomplete / totalHklCombos for one
            // cut short by a full candidate buffer (exact lower bound). Not
            // meaningful after a user Stop.
            searchedFraction: stoppedEarly
                ? Math.min(1, Math.min(firstIncomplete, dispatchedEnd, totalHklCombos) / Math.max(1, totalHklCombos))
                : 1,
            diagnostics: {
                system: cfg.systemName,
                // Most peaks any candidate kept inside the FoM error budget,
                // out of how many were scored. Short of nPeaksScored means no
                // cell ever fitted the whole set.
                peaksInBudget: diag.peaksInBudget,
                nPeaksScored: Math.min(configViewU32[2], 32),
                // Volume range of cells that cleared the axis test, BEFORE the
                // volume gate. null when nothing cleared the axis test at all.
                volMin: diag.volMin === 0xFFFFFFFF ? null : diag.volMin,
                volMax: diag.volMax === 0 && diag.volMin === 0xFFFFFFFF ? null : diag.volMax,
                maxVolume: configViewF32[10],
                minVolume: configViewF32[14],
                fomThreshold: configViewF32[11],
            },
        };
    }

    // Per-system entry points. runGpuSystem (js/indexing/run.js) calls these by
    // name through cfg.engineMethod in GPU_SYSTEM_CONFIG.
    runCubicSolver(...args) {
        return this._runSolver(WebGPUEngine.SYSTEM_CONFIGS.cubic, ...args);
    }
    runTetragonalSolver(...args) {
        return this._runSolver(WebGPUEngine.SYSTEM_CONFIGS.tetragonal, ...args);
    }
    runHexagonalSolver(...args) {
        return this._runSolver(WebGPUEngine.SYSTEM_CONFIGS.hexagonal, ...args);
    }
    runOrthoSolver(...args) {
        return this._runSolver(WebGPUEngine.SYSTEM_CONFIGS.orthorhombic, ...args);
    }
    runMonoclinicSolver(...args) {
        return this._runSolver(WebGPUEngine.SYSTEM_CONFIGS.monoclinic, ...args);
    }
    runTriclinicSolver(...args) {
        return this._runSolver(WebGPUEngine.SYSTEM_CONFIGS.triclinic, ...args);
    }
}
