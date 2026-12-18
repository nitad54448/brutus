// js/peaks/peak-controls.js
// Peak-search sliders and the 2θ range controls.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

// echelle log, 0.1% c'est suffisant ?
const minPeak = BRUTUS_LIMITS.peak.minThreshold;
const maxPeak = BRUTUS_LIMITS.peak.maxThreshold;
const minLog = Math.log(minPeak);
const maxLog = Math.log(maxPeak);
const scale = (maxLog - minLog) / 100;
function valueToLogSlider(value) {
    if (!isFinite(value) || value <= 0) return 0;
    return (Math.log(value) - minLog) / scale;
}
function logSliderToValue(position) {
    if (!isFinite(position)) return minPeak;
    return Math.exp(minLog + scale * position);
}
// findPeaks is defined in js/peaks/peak-finder.js, which loads later;
// the call is deferred to the timer. Cancellable, unlike debounce(): a
// re-detection still pending from a range or wavelength change must not fire
// after a hand edit made within its 250 ms and replace that edit
// (cancelPendingFindPeaks, called on every hand edit and session reset).
//
// Nor on another pattern: a change made just before a file load, a project
// open or a run restore (a typed limit whose 'change' fires on the blur of
// the click that opens it) re-detected the peaks of the session that replaced
// it, discarding a restored run's own peak list. Every load, open, restore and
// unload assigns a new fullExperimentalData object.
let pendingFindPeaks = null;
const debouncedFindPeaks = (...args) => {
    clearTimeout(pendingFindPeaks);
    const pattern = fullExperimentalData;
    pendingFindPeaks = setTimeout(() => {
        pendingFindPeaks = null;
        if (fullExperimentalData === pattern) findPeaks(...args);
    }, 250);
};
const cancelPendingFindPeaks = () => { clearTimeout(pendingFindPeaks); pendingFindPeaks = null; };
// Hand edits of the peak list, counted (markPeaksEdited, js/peaks/peak-table.js),
// so that the redraw below can tell an edit made while it was pending.
let peakHandEdits = 0;
const notePeakHandEdit = () => { peakHandEdits++; cancelPendingFindPeaks(); };
let peakHandEditsAtRedrawRequest = 0;
// The pattern the last redraw request was made on: a session that replaced it
// within the 250 ms has drawn itself, and its peaks are its own.
let redrawRequestPattern = null;
const runUpdateAndRedraw = debounce(() => {
    if (isIndexing) return;
    if (fullExperimentalData !== redrawRequestPattern) return;
    if (!fullExperimentalData || !fullExperimentalData.tth.length) return;
    // A hand edit made within the 250 ms this redraw waited. The data and the
    // plot still follow the new radiation (the controls already show it), but
    // the re-detection that ends the redraw would replace that edit without a
    // word -- the user was asked, if at all, before they made it.
    const editedMeanwhile = peakHandEdits !== peakHandEditsAtRedrawRequest;
    // Raw (unstripped) data before AND after means only the wavelength moved.
    const unchanged = workingExperimentalData === fullExperimentalData;
    updateWorkingData();
    const dataChanged = !(unchanged && workingExperimentalData === fullExperimentalData);
    if (xrdChart) {
        if (xAxisMode === 'd' || xAxisMode === 'q') {
            rebuildPlot(true);
        } else {
            // Stripping and deconvolution both change the intensities, so the
            // ordinate is rescaled as well as redrawn.
            setExperimentalTrace(true); // pas d'animation, sinon c'est trop lent
            rebuildHklList();
        }
    }
    // findPeaks() REPLACES pickedPeaks. A preset change or a typed wavelength
    // that leaves the plotted data untouched must not discard hand edits --
    // the same rule as the wavelength 'change' handler in js/core/inputs.js;
    // the callers have already re-derived d / q and the Ka2 flags for the new wavelength.
    // When the data DID change (stripping switched off) the callers asked
    // before discarding a hand-edited list (confirmPeakRedetect, wavelength.js).
    if (!editedMeanwhile && (dataChanged || !peaksManuallyEdited)) {
        findPeaks();
    } else if (dataChanged) {
        updateAllMarkers();
        showStatus('The plotted data changed while you were editing the peaks: your edits were kept. ' +
                   'Move a peak-finding slider to re-detect on the new data (this will discard manual peak edits).',
                   'info', 9000);
    } else {
        updateAllMarkers();
        showStatus('Wavelength changed. The background window is set in Q, so it is now stale — ' +
                   'move a peak-finding slider to re-detect (this will discard manual peak edits).',
                   'info', 9000);
    }
}, 250);
// Each request notes the edit count it was made at; the last request is the
// one that runs.
const debouncedUpdateAndRedraw = () => {
    peakHandEditsAtRedrawRequest = peakHandEdits;
    redrawRequestPattern = fullExperimentalData;
    runUpdateAndRedraw();
};
// log slider, 
const initialPeakThreshold = BRUTUS_LIMITS.peak.initialThreshold;
ui.peakThresholdSlider.value = valueToLogSlider(initialPeakThreshold);
ui.peakThresholdValue.textContent = initialPeakThreshold.toFixed(1);
// sliders
const setupTthSliders = () => {
    // Now uses workingExperimentalData, depuis 22 oct 2025, Ka2 stripping, le 15 nov vanCittert
    if (workingExperimentalData.tth.length === 0) return;
    const dataMin = workingExperimentalData.tth[0];
    const dataMax = workingExperimentalData.tth[workingExperimentalData.tth.length - 1];
    // A 0.01 degree grid on round numbers, so a limit such as 5 or 60 can be
    // set exactly (typed, or dragged). The step used to be 1/2000 of the scan
    // counted from its first point: 0.074 degree on a 2-150 degree pattern,
    // and never a round value.
    const step = 0.01;
    const min = Math.floor(dataMin * 100) / 100, max = Math.ceil(dataMax * 100) / 100;
    [ui.tthMinSlider, ui.tthMaxSlider].forEach(el => { el.disabled = false; Object.assign(el, { min, max, step }); });
    const initialMin = Math.floor(dataMin);
    const initialMax = Math.ceil(dataMax);
    ui.tthMinSlider.value = initialMin;
    ui.tthMaxSlider.value = initialMax;
    // Label what the slider holds: it clamps the rounded value into [min, max].
    ui.tthMinValue.textContent = Number(ui.tthMinSlider.value).toFixed(2);
    ui.tthMaxValue.textContent = Number(ui.tthMaxSlider.value).toFixed(2);
    syncTthEntries();
    updatePlotRange(true);
};
// The 2-theta limits as numbers beside the sliders. They are views of the
// sliders, which stay the single holders of the range: a typed value is put
// into its slider and the slider's own handler does the rest.
const tthEntries = (typeof document !== 'undefined' && document.querySelector)
    ? { min: document.querySelector('[data-tth-entry="min"]'), max: document.querySelector('[data-tth-entry="max"]') }
    : { min: null, max: null };
const syncTthEntries = () => {
    for (const [which, slider] of [['min', ui.tthMinSlider], ['max', ui.tthMaxSlider]]) {
        const entry = tthEntries[which];
        if (!entry || !slider) continue;
        entry.disabled = !!slider.disabled;
        if (slider.disabled && !Number.isFinite(parseFloat(slider.max))) { entry.value = ''; continue; }
        entry.min = slider.min; entry.max = slider.max;
        if (document.activeElement !== entry) entry.value = Number(slider.value).toFixed(2);
    }
};
for (const [which, slider] of [['min', ui.tthMinSlider], ['max', ui.tthMaxSlider]]) {
    const entry = tthEntries[which];
    if (!entry || !slider || typeof entry.addEventListener !== 'function') continue;
    entry.addEventListener('change', () => {
        const typed = Number(entry.value);
        if (entry.value.trim() !== '' && Number.isFinite(typed) && !slider.disabled) {
            slider.value = Math.min(Number(slider.max), Math.max(Number(slider.min), typed));
            slider.dispatchEvent(new Event('input'));
        }
        entry.blur();
        syncTthEntries();
    });
    entry.addEventListener('keydown', (e) => { if (e.key === 'Enter') entry.dispatchEvent(new Event('change')); });
    // The sliders are enabled and disabled from several places (a run, a load,
    // an unload): follow them.
    if (typeof MutationObserver === 'function') {
        new MutationObserver(syncTthEntries).observe(slider, { attributes: true, attributeFilter: ['disabled', 'min', 'max'] });
    }
}
const updatePlotRange = (updateYScale = false) => {
    if(!xrdChart) return;
    const min = parseFloat(ui.tthMinSlider.value);
    const max = parseFloat(ui.tthMaxSlider.value);
    // The sliders are always in 2-theta, the axis may not be. Map both ends
    // and take the numeric extremes, because d runs the other way round.
    // In d the lower end is held to the first measured point: the slider's
    // 0.01-degree grid floors a scan starting below 0.01 deg to 0, where d
    // tends to infinity (8.8e5 A at the 1e-4 deg clamp of the d axis).
    const dataLo = workingExperimentalData.tth.length ? workingExperimentalData.tth[0] : min;
    const xa = xF(xAxisMode === 'd' ? Math.max(min, dataLo) : min), xb = xF(max);
    xrdChart.options.scales.x.min = Math.min(xa, xb);
    xrdChart.options.scales.x.max = Math.max(xa, xb);
    if (updateYScale) {
        const visibleIntensities = workingExperimentalData.intensity.filter((_, index) => {
            const tth = workingExperimentalData.tth[index];
            return tth >= min && tth <= max;
        });
        const yb = yBoundsFor(visibleIntensities.length ? visibleIntensities : workingExperimentalData.intensity);
        xrdChart.options.scales.y.min = yb.min;
        xrdChart.options.scales.y.max = yb.max;
    }
    xrdChart.update('none');
    updateAllMarkers();
};
// A range change re-detects the peaks -- unless the list was curated by hand.
// Re-detection REPLACES pickedPeaks, and the range sliders sit on the Data tab
// where nobody expects them to discard peak edits. The search, Refine and the
// space-group dialogs already ignore peaks outside the range, so a curated
// list only needs its markers and the Index button refreshed.
const notifyRangeKeepsEdits = debounce(() => showStatus(
    '2θ range changed: the hand-edited peak list is kept (peaks outside the range are not used). ' +
    'Move a peak-finding slider to re-detect.', 'info', 7000), 400);
const afterTthRangeChange = () => {
    updatePlotRange();
    if (peaksManuallyEdited) {
        if (typeof updateStartIndexingButtonState === 'function') updateStartIndexingButtonState();
        notifyRangeKeepsEdits();
    } else {
        debouncedFindPeaks();
    }
};
ui.tthMinSlider.addEventListener('input', () => {
    let minVal = parseFloat(ui.tthMinSlider.value);
    let maxVal = parseFloat(ui.tthMaxSlider.value);
    if (minVal >= maxVal) { minVal = maxVal - parseFloat(ui.tthMinSlider.step); ui.tthMinSlider.value = minVal; }
    ui.tthMinValue.textContent = minVal.toFixed(2);
    syncTthEntries();
    afterTthRangeChange();
});
 ui.tthMaxSlider.addEventListener('input', () => {
    let minVal = parseFloat(ui.tthMinSlider.value);
    let maxVal = parseFloat(ui.tthMaxSlider.value);
    if (maxVal <= minVal) { maxVal = minVal + parseFloat(ui.tthMaxSlider.step); ui.tthMaxSlider.value = maxVal; }
    ui.tthMaxValue.textContent = maxVal.toFixed(2);
    syncTthEntries();
    afterTthRangeChange();
});
ui.ballRadiusSlider.addEventListener('input', () => { ui.ballRadiusValue.textContent = parseFloat(ui.ballRadiusSlider.value).toFixed(3); debouncedFindPeaks(); });
ui.smoothingWidthSlider.addEventListener('input', () => { ui.smoothingWidthValue.textContent = parseFloat(ui.smoothingWidthSlider.value).toFixed(3); debouncedFindPeaks(); });
ui.peakThresholdSlider.addEventListener('input', () => { const value = logSliderToValue(parseFloat(ui.peakThresholdSlider.value)); ui.peakThresholdValue.textContent = value.toFixed(1); debouncedFindPeaks(); });
if (ui.peakProminenceSlider) {
    ui.peakProminenceSlider.addEventListener('input', () => {
        ui.peakProminenceValue.textContent = ui.peakProminenceSlider.value;
        debouncedFindPeaks();
    });
}
