// js/main.js
// Startup. Runs last, after every module has defined what it owns.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

const appFooter = document.getElementById('app-footer');
if (appFooter) appFooter.textContent = APP_VERSION_LABEL;

setupWorker();
handleWavelengthPresetChange({ onLoad: true });
// Startup work that reports through showStatus and the UI helpers. It used
// to run near the top of this file, before `const showStatus` was
// initialised: on a browser without navigator.gpu the catch block hit the
// TDZ, threw a ReferenceError, and never disabled the GPU checkboxes.
loadSpaceGroupData();
checkWebGPUCapabilities();
// Closing or reloading the tab would discard a run in progress, its
// solutions, hand-edited peaks, or the run History (which outlives Unload and
// pattern loads, so it can be all that is left): ask the browser to confirm first.
window.addEventListener('beforeunload', (e) => {
    if (isIndexing || solutions.length || peaksManuallyEdited ||
        (typeof workspaceHistory !== 'undefined' && workspaceHistory.length)) {
        e.preventDefault();
        e.returnValue = '';   // what Chrome before 119 and some WebViews still need to ask
    }
});
