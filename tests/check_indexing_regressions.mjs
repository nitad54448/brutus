// Indexing-run regressions that need no GPU: the solution caps, the in-run
// reservoir, the final sieve report, the finalize snapshot, the refinement
// pool lifecycle, the CPU worker message errors, and the WebGPU engine's
// shader/pipeline bookkeeping and host-side checks (with a mock device).
// Run: node --test tests/check_indexing_regressions.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8');

function harness(extra = {}) {
    const element = () => ({value:'0',checked:false,disabled:false,textContent:'',style:{},dataset:{},
        classList:{add(){},remove(){}},addEventListener(){},setAttribute(){},parentElement:{style:{}}});
    const nodes = new Map();
    const getElement = id => { if (!nodes.has(id)) nodes.set(id, element()); return nodes.get(id); };
    const ui = new Proxy({}, {get(target,key) { return target[key] ||= element(); }});
    ui.systemCheckboxes = ['cubic','orthorhombic'].map(value => ({...element(),value,checked:true}));
    ui.tabButtons = []; ui.tabPanels = [];
    ui.wavelengthPreset = {...element(), options: [], selectedIndex: 0};
    ui.tthMinSlider.value = '5'; ui.tthMaxSlider.value = '80';
    const workers = [];
    class FakeWorker {
        constructor(url) { this.url = url; this.posted = []; this.terminated = false; workers.push(this); }
        postMessage(message) { this.posted.push(message); }
        terminate() { this.terminated = true; }
    }
    const context = vm.createContext({
        console:{log(){},warn(){},error(){}}, URL, setTimeout, clearTimeout,
        performance:{now:() => Date.now()}, ui, navigator:{hardwareConcurrency:4}, Worker:FakeWorker,
        APP_VERSION_QS:'?v=test', requestAnimationFrame(){}, window:{addEventListener(){}},
        document:{getElementById:getElement, querySelector:() => element()},
        statusTextElement:null, throttledSetStatusText(){}, updateAllMarkers(){},
        showStatus(){}, perfStart:() => () => {}, updateStartIndexingButtonState(){},
        getWavelength:() => 1.54056, getTthError:() => 0.03, getImpurityPeaks:() => 0, getMaxVolume:() => 2000,
        getFomThreshold:() => 1.25, getCandidateCells:() => 100000,
        getHklPercentPerUnknown:() => 5, getSearchDepth:() => 3,
        GPUShaderStage:{COMPUTE:4}, GPUBufferUsage:{STORAGE:128, COPY_DST:8, COPY_SRC:4, MAP_READ:1, UNIFORM:64},
        ...extra,
    });
    const run = source => vm.runInContext(source, context);
    for (const match of read('js/crystallography/manifest.js').matchAll(/^\s*'([^']+\.js)',\s*$/gm)) {
        run(read('js/crystallography/' + match[1]));
    }
    run(read('js/core/state.js'));
    run(`function setUIState(value) { isIndexing = value; }
        const spaceGroupData = null;
        let explainedWith = null;
        function explainNoSolutions(gpu, cpu, ctx) { explainedWith = ctx; return ['stub']; }`);
    run(read('js/indexing/diagnostics.js').replace(/^const explainNoSolutions[\s\S]*$/m, ''));
    run(read('js/gpu/webgpu-engine.js'));
    run(read('js/gpu/gpu-setup.js'));
    run(read('js/indexing/solutions.js'));
    run(read('js/indexing/worker-pool.js'));
    run(read('js/indexing/run.js'));
    return {context, run, workers};
}

const cubic = (a, m20, extra = {}) => ({system:'cubic', a, b:a, c:a, alpha:90, beta:90, gamma:90,
    volume:a * a * a, m20, ...extra});

test('selectWithSystemReserve: floor(cap / systems) each, the rest to the best, odd counts and short systems', () => {
    const {run} = harness();
    const selectWithSystemReserve = run('selectWithSystemReserve');
    const systems = ['cubic','hexagonal','tetragonal','orthorhombic','monoclinic','triclinic'];
    // Best first: every cubic cell outranks every other one.
    const ranked = systems.flatMap((system, s) =>
        Array.from({length:20}, (_, i) => ({system, m20:1000 - 100 * s - i})));
    const count = (list) => Object.fromEntries(systems.map(s => [s, list.filter(x => x.system === s).length]));
    let out = selectWithSystemReserve(ranked, 50);
    // 6 systems: 8 each (48), the 2 places left go to the best remaining (cubic).
    assert.equal(out.length, 50);
    assert.deepEqual(count(out), {cubic:10, hexagonal:8, tetragonal:8, orthorhombic:8, monoclinic:8, triclinic:8});
    // Three systems: 16 each (48), 2 more to the best.
    out = selectWithSystemReserve(ranked.filter(x => ['cubic','monoclinic','triclinic'].includes(x.system)), 50);
    assert.equal(out.length, 50);
    assert.equal(out.filter(x => x.system === 'cubic').length, 18);
    // A system with fewer cells than its share keeps all of them; the rest go by rank.
    const short = [...Array.from({length:100}, (_, i) => ({system:'cubic', m20:500 - i})),
                   {system:'triclinic', m20:3}, {system:'triclinic', m20:2}];
    out = selectWithSystemReserve(short, 50);
    assert.equal(out.length, 50);
    assert.equal(out.filter(x => x.system === 'triclinic').length, 2);
    // Order of the ranked list is kept.
    assert.deepEqual(out.map(x => x.m20), [...out.map(x => x.m20)].sort((p, q) => q - p));
    // At or under the cap: a copy, untouched.
    const few = ranked.slice(0, 5);
    assert.deepEqual(selectWithSystemReserve(few, 50), few);
    assert.notEqual(selectWithSystemReserve(few, 50), few);
});

test('the in-run reservoir prune keeps cells of earlier runs', () => {
    const {run} = harness();
    run(`indexingRunToken = 5;
        solutions = [0, 1, 2].map(i => ({...${JSON.stringify(cubic(9, 3))}, a: 9 + i, b: 9 + i, c: 9 + i,
            volume: (9 + i) ** 3, _runToken: 4, _fitContext: 'old'}));`);
    run(`for (let i = 0; i < 510; i++) {
            const a = 3 + i * 0.01;
            handleNewSolution({system:'cubic', a, b:a, c:a, alpha:90, beta:90, gamma:90, volume:a ** 3, m20:10 + i}, 5, 'new');
        }`);
    const state = run(`({total: solutions.length,
        old: solutions.filter(s => s._runToken === 4).length,
        current: solutions.filter(s => s._runToken === 5).length,
        worstKept: Math.min(...solutions.filter(s => s._runToken === 5).map(s => s.m20))})`);
    // The 501st current cell triggers the cut: the current run goes to 400,
    // the 3 earlier cells stay; then 9 more arrive.
    assert.equal(state.old, 3);
    assert.equal(state.current, 409);
    assert.equal(state.total, 412);
    assert.ok(state.worstKept > 10, 'the prune drops the current run\'s weakest cells first');
});

test('many cells of earlier runs neither shrink this run\'s reservoir nor make every cell re-sort the list', () => {
    const {run} = harness();
    run(`indexingRunToken = 5;
        solutions = Array.from({length: 150}, (_, i) => ({...${JSON.stringify(cubic(9, 3))}, a: 20 + i * 0.01, b: 20 + i * 0.01,
            c: 20 + i * 0.01, volume: (20 + i * 0.01) ** 3, _runToken: 4, _fitContext: 'old'}));
        globalThis.__add = (n, from) => { for (let i = from; i < from + n; i++) {
            const a = 3 + i * 0.01;
            handleNewSolution({system:'cubic', a, b:a, c:a, alpha:90, beta:90, gamma:90, volume:a ** 3, m20:10 + i}, 5, 'new');
        } };
        __add(450, 0);`);
    // 600 in the list, 450 of them this run's: under the limit, nothing cut,
    // and the list is still in arrival order (no prune has sorted it).
    let state = run(`({total: solutions.length, current: solutions.filter(s => s._runToken === 5).length,
        arrival: solutions.slice(150).every((s, i) => s.m20 === 10 + i)})`);
    assert.equal(state.total, 600);
    assert.equal(state.current, 450);
    assert.equal(state.arrival, true);
    run('__add(51, 450);');
    state = run(`({old: solutions.filter(s => s._runToken === 4).length, current: solutions.filter(s => s._runToken === 5).length,
        worstKept: Math.min(...solutions.filter(s => s._runToken === 5).map(s => s.m20))})`);
    // The 501st cell of this run cuts it to 400; the 150 earlier cells stay.
    assert.equal(state.old, 150);
    assert.equal(state.current, 400);
    assert.equal(state.worstKept, 10 + 101);
});

test('the final sieve counts and reports the cells it removes as invalid', () => {
    const {run} = harness();
    run(`globalThis.__messages = []; showStatus = (m) => __messages.push(m);`);
    const out = run(`applyFinalSieve([${JSON.stringify(cubic(4, 50, {_fitContext:'x'}))},
        {system:'cubic', a:5, volume:NaN, m20:20, _fitContext:'x'},
        {system:'cubic', a:6, volume:216, m20:0, _fitContext:'x'}, null])`);
    assert.equal(out.length, 1);
    assert.equal(run('lastSieveReport.invalid'), 2);
    assert.match(run('__messages.join(" ")'), /2 cell\(s\) without a valid volume or M\(20\) removed/);
    // The quiet parent selection says nothing.
    run(`__messages.length = 0; applyFinalSieve([{system:'cubic', a:5, volume:NaN, m20:20}], {quiet:true});`);
    assert.equal(run('__messages.length'), 0);
});

test('finalizeIndexing explains an empty run with the run\'s own parameters, not the controls', () => {
    const {run} = harness();
    run(`isIndexing = true; indexingRunToken = 3; indexingStartTime = performance.now() - 50;
        solutions = []; pickedPeaks = [{tth:10}, {tth:20}, {tth:30, ka2Suspect:true}, {tth:40}];
        lastRunParameters = {wavelength:0.70932, tthError:0.02, impurityPeaks:2, maxVolume:5000,
            tthMin:5, tthMax:60, peaksUsed:17};
        lastSystemSearchStats = ['cubic', 'triclinic'].map(system => ({system, label:system, mode:'GPU',
            taskIndex:-1, nHkl:null, nPeaks:null, total:null, done:0, candidates:null, timeMs:null,
            truncated:null, note:''}));
        // What a device loss leaves behind: the GPU-only system unchecked.
        ui.systemCheckboxes.forEach(cb => { cb.checked = cb.value === 'cubic'; });
        finalizeIndexing(false, 3);`);
    const ctx = run('explainedWith');
    assert.equal(ctx.lambda, 0.70932);
    assert.equal(ctx.tthError, 0.02);
    assert.equal(ctx.maxVolume, 5000);
    assert.equal(ctx.tthMax, 60);
    assert.equal(ctx.nPeaks, 17);
    assert.deepEqual([...ctx.systems], ['cubic', 'triclinic']);
    assert.equal(run('isIndexing'), false);
    // Systems the run decided at the outset not to search are not listed as its systems:
    // GPU-only without a GPU (mode null), too few peaks. One it did not reach stays.
    run(`isIndexing = true; lastSystemSearchStats = [
            {system:'cubic', label:'cubic', mode:'CPU', taskIndex:0, total:null, done:0, truncated:null, note:''},
            {system:'triclinic', label:'triclinic', mode:null, taskIndex:-1, total:null, done:0, truncated:null, note:'skipped (GPU required)'},
            {system:'monoclinic', label:'monoclinic', mode:'GPU', taskIndex:-1, total:null, done:0, truncated:null, note:'skipped (needs 8 peaks)'},
            {system:'orthorhombic', label:'orthorhombic', mode:'GPU', taskIndex:-1, total:null, done:0, truncated:null, note:''}];
        finalizeIndexing(false, 3);`);
    assert.deepEqual([...run('explainedWith').systems], ['cubic', 'orthorhombic']);
    // Without recorded parameters (a run that failed before recording them)
    // the controls are the fallback.
    run(`isIndexing = true; lastRunParameters = null; lastSystemSearchStats = []; finalizeIndexing(false, 3);`);
    const fallback = run('explainedWith');
    assert.equal(fallback.lambda, 1.54056);
    assert.equal(fallback.maxVolume, 2000);
    assert.deepEqual([...fallback.systems], ['cubic']);
});

test('refinement pool: an init failure stops respawns, an unreadable message frees the worker, release drops the run payload', () => {
    const {run, workers} = harness();
    const failures = [];
    const RefinementWorkerPool = run('RefinementWorkerPool');
    const pool = new RefinementWorkerPool(2, () => {}, (m) => failures.push(m));
    pool.init({baseParams:{peaks:[1, 2, 3]}});
    assert.equal(workers.length, 2);
    const [w0, w1] = pool.workers;
    // The worker loaded scripts that do not define refineAndTestSolution.
    pool._onMessage({data:{type:'cellError', message:'refineAndTestSolution is not defined'}}, w0);
    assert.equal(pool.workers.length, 1);
    pool.refineBatch([{a:1}, {a:2}]);
    assert.equal(workers.length, 2, 'no respawn after an init failure: the same files would fail again');
    assert.equal(pool.pendingResolvers.size, 1);
    // A message the main thread cannot read: the worker goes, its batch is freed.
    w1.onmessageerror();
    assert.equal(pool.workers.length, 0);
    assert.equal(pool.pendingResolvers.size, 0);
    assert.ok(failures.length >= 2);
    // The next run starts afresh.
    pool.init({baseParams:{peaks:[4]}});
    assert.equal(pool.workers.length, 2);
    assert.ok(pool._initPayload);
    pool.release();
    assert.equal(pool._initPayload, null, 'release() must not keep the run\'s peak list');
    // A late refineBatch after release spawns nothing and sends nothing.
    const before = workers.length;
    pool.refineBatch([{a:1}]);
    assert.equal(workers.length, before);
});

test('refinement pool: a worker that fails before it is ready stops respawns; one that fails after is replaced', () => {
    const {run, workers} = harness();
    const failures = [];
    const RefinementWorkerPool = run('RefinementWorkerPool');
    const pool = new RefinementWorkerPool(2, () => {}, (m) => failures.push(m));
    pool.init({baseParams:{peaks:[1, 2, 3]}});
    const [w0, w1] = pool.workers;
    // w1 loaded its scripts; w0's importScripts failed (an error event, no message).
    pool._onMessage({data:{type:'ready'}}, w1);
    w0.onerror({message:'NetworkError: failed to load'});
    assert.equal(pool.workers.length, 1);
    assert.match(failures.at(-1), /could not start/);
    pool.refineBatch([{a:1}]);
    assert.equal(workers.length, 2, 'no respawn: the same files would fail again');
    // Next run: the count starts again (w1, still busy with the batch above, is
    // replaced too), and a crash after 'ready' is replaced.
    pool.release();
    pool.init({baseParams:{peaks:[4]}});
    assert.equal(pool.workers.length, 2, 'the next run tops the pool up again');
    const [w2, w3] = pool.workers;
    pool._onMessage({data:{type:'ready'}}, w2);
    pool._onMessage({data:{type:'ready'}}, w3);
    w2.onerror({message:'out of memory'});
    assert.match(failures.at(-1), /some candidates were not refined/);
    const spawned = workers.length;
    pool.refineBatch([{a:1}]);
    assert.equal(workers.length, spawned + 1, 'a worker that crashed after starting is replaced');
    // 'ready' arriving between runs is still recorded; an idle worker dying then reports to no run.
    pool.release();
    const idle = pool.workers.find(w => !w.activeBatches.size);
    assert.ok(idle, 'an idle worker is kept for the next run');
    idle.ready = false;
    pool._onMessage({data:{type:'ready'}}, idle);
    assert.equal(idle.ready, true);
    const before = failures.length;
    idle.onerror({message:'gone'});
    assert.equal(failures.length, before);
    assert.ok(!pool.workers.includes(idle));
});

test('a CPU search whose message cannot be read settles instead of hanging the run', async () => {
    const {run, workers} = harness();
    run(`webGPUSupportsCompute = false; setupWorker();
        ui.systemCheckboxes.forEach(cb => { cb.checked = cb.value === 'cubic'; });
        pickedPeaks = [{tth:20}, {tth:30}, {tth:40}, {tth:50}];`);
    const pending = run('startIndexing()');
    // Let the run reach the worker launch.
    for (let i = 0; i < 5 && !workers.length; i++) await new Promise(r => setTimeout(r, 0));
    const cpu = workers.find(w => w.url.includes('index-worker.js'));
    assert.ok(cpu, 'the CPU search worker was started');
    cpu.onmessageerror();
    await pending;
    assert.equal(run('isIndexing'), false);
    assert.ok(cpu.terminated);
    assert.ok(run('indexingFailures').some(m => /CPU search for cubic failed/.test(m)));
});

test('GPU pre-filter checks every field a system has', () => {
    const {run} = harness();
    const ok = (cell) => run('WebGPUEngine').cellPassesPrefilter(cell, 2, 50);
    assert.equal(ok({a:5, system:'cubic'}), true);
    assert.equal(ok({a:5, c:NaN, system:'tetragonal'}), false);
    assert.equal(ok({a:5, b:60, c:6, system:'orthorhombic'}), false);
    assert.equal(ok({a:5, b:6, c:7, beta:NaN, system:'monoclinic'}), false);
    assert.equal(ok({a:5, b:6, c:7, beta:105, system:'monoclinic'}), true);
    assert.equal(ok({a:5, b:6, c:7, alpha:80, beta:100, gamma:180, system:'triclinic'}), false);
    assert.equal(ok({a:NaN, system:'cubic'}), false);
    assert.equal(ok(null), false);
    // The shader compares in f32: a cell it kept at a limit that f32 rounds up
    // (50.2 -> 50.2000007...) is kept here too, and one past it is not.
    const at = (a, max) => run('WebGPUEngine').cellPassesPrefilter({a, system:'cubic'}, 2, max);
    assert.ok(Math.fround(50.2) > 50.2);
    assert.equal(at(Math.fround(50.2), 50.2), true);
    assert.equal(at(50.21, 50.2), false);
});

// A device just capable enough for loadShader / createPipeline and the
// validation at the top of _runSolver.
function mockEngine({context, run}, sources) {
    const fetches = new Map();
    context.fetch = (url) => new Promise((resolve) => {
        const respond = () => resolve({ok:true, status:200, text:async () => sources[url]});
        fetches.set(url, respond);
    });
    const engine = new (run('WebGPUEngine'))();
    engine.device = {
        limits:{maxStorageBufferBindingSize:1 << 30, maxBufferSize:1 << 30, maxComputeWorkgroupsPerDimension:65535},
        createShaderModule:({code}) => ({code}),
        createBindGroupLayout:() => ({}),
        createPipelineLayout:() => ({}),
        createComputePipelineAsync:async (d) => ({module:d.compute.module, entryPoint:d.compute.entryPoint}),
    };
    return {engine, fetches};
}

test('a stopped run finishing its loadShader late cannot swap the next run\'s shader or pipeline', async () => {
    const h = harness();
    const WebGPUEngine = h.run('WebGPUEngine');
    WebGPUEngine._shaderTextCache.clear();
    const sources = {
        A: '@compute @workgroup_size(4, 4, 1) fn main_a() {}',
        B: '@compute @workgroup_size(8, 8, 1) fn main_b() {}',
    };
    const {engine, fetches} = mockEngine(h, sources);
    // Run A (stopped) is still fetching its shader when run B starts.
    const loadA = engine.loadShader('A');
    const loadB = engine.loadShader('B');
    fetches.get('B')();
    await loadB;
    const pipelineB = await engine.createPipeline('main_b', 'B');
    assert.equal(pipelineB.module.code, sources.B);
    fetches.get('A')();
    await loadA;
    assert.equal(engine.shaderModule.code, sources.B, 'the late module must not become the current one');
    // A stale createPipeline for A now leaves this.pipeline and the "current"
    // workgroup size pointing at A (4 x 4)...
    await engine.createPipeline('main_a', 'A');
    assert.equal(engine.pipeline.entryPoint, 'main_a');
    // ...but a run that names its kernel gets B's pipeline and B's geometry:
    // it passes the 8 x 8 workgroup check and stops at the packing check.
    const cfg = WebGPUEngine.SYSTEM_CONFIGS.cubic;
    const args = [new Float32Array([0.1]), new Float32Array(8), new Uint32Array([0]), null,
        new Float32Array([0.001]), null, {stop:false}];
    await assert.rejects(engine._runSolver(cfg, ...args, {hklPacking:'raw', shaderUrl:'B', entryPoint:'main_b'}),
        /packing mismatch/);
    // Without the key the last pipeline (A, 4 x 4) is used, and refused.
    await assert.rejects(engine._runSolver(cfg, ...args, {hklPacking:'raw'}), /workgroup_size\(4, 4, 1\)/);
});

test('the engine refuses an HKL range whose last chunk would wrap the shaders\' u32 index', async () => {
    const h = harness();
    const WebGPUEngine = h.run('WebGPUEngine');
    WebGPUEngine._shaderTextCache.clear();
    const {engine, fetches} = mockEngine(h, {B:'@compute @workgroup_size(8, 8, 1) fn main_b() {}'});
    const load = engine.loadShader('B'); fetches.get('B')(); await load;
    await engine.createPipeline('main_b', 'B');
    // C(n, K) just under 2^32: legal on its own, but z_offset + global_id.y of
    // the last 131,064-wide chunk passes 2^32 - 1.
    engine.generateBinomialTable = (n, k) => {
        const table = new Uint32Array((n + 1) * (k + 1));
        table[n * (k + 1) + k] = 0xFFFFFFF0;
        return table;
    };
    const cfg = WebGPUEngine.SYSTEM_CONFIGS.cubic;
    await assert.rejects(engine._runSolver(cfg, new Float32Array([0.1]), new Float32Array(8), new Uint32Array([0]),
        null, new Float32Array([0.001]), null, {stop:false},
        {hklPacking:'products/v1', max_solutions:10, shaderUrl:'B', entryPoint:'main_b'}), /32-bit index/);
});

test('every shader range gate is a positive test, so a NaN cannot pass', () => {
    for (const name of ['ortho_solver', 'monoclinic_solver', 'triclinic_solver', 'highsym_solver']) {
        const src = read(`shaders/${name}.wgsl`).replace(/\/\/[^\n]*/g, '');
        // `x < limit` / `x > limit` used as a rejection: a NaN slips through.
        // (The FoM test `avg > fom_threshold` is not a range gate: its caller
        // accepts only `avg < threshold`, which a NaN fails.)
        const negative = src.match(/if \([^)]*\b\w+ (<|>) (config\.f_params2\.\w|config\.f_params\.z|config\.f_params3\.\w|min_ax|max_ax|min_ang|max_ang)\b[^)]*\)\s*\{\s*return/g) || [];
        assert.deepEqual(negative, [], `${name}: negative range test(s) left`);
    }
});
