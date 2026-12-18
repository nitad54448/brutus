// js/report/pdf-report.js
// PDF report.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

// 5. Action: Single Report
document.getElementById('ctx-report').addEventListener('click', () => {
    const target = ctxTargetSolution();
    if (target) {
        // Call report function with the specific solution
        generatePDFReport(target);
    }
});
//main report function, on peut optimiser...
// Above this many pages the user is asked before the report is saved.
const REPORT_PAGE_WARN = BRUTUS_LIMITS.workspace.reportPageWarn;
// One report at a time. The header button, the Solution menu and the report
// button all reach generatePDFReport, and only the last is disabled meanwhile.
let pdfReportBusy = false;
const generatePDFReport = async (singleSolution = null) => {
const solutionsToReport = singleSolution ? [singleSolution] : displayedSolutions;

if (pdfReportBusy) {
    showStatus('A report is already being generated.', 'info', 3000);
    return;
}
if (displayedSolutions.length === 0) {
    showStatus("No solutions found to generate a report.", 'info');
    return;
}

const tthMinVal = parseFloat(ui.tthMinSlider.value);
const tthMaxVal = parseFloat(ui.tthMaxSlider.value);
// The peak list, its fingerprint, the wavelength and the 2-theta error are
// read ONCE, here, before the report first yields to the browser (to paint
// "Generating..."): the peak table stays editable meanwhile, and a list read
// again later could differ from the one the table and the analysis below were
// built from -- the Ka2 parents of the table are indices into it. Copies, so
// that a flag toggled in place (Ka2 "real") cannot reach the report either.
const peaksAtStart = pickedPeaks.map(p => ({ ...p }));
const peakListPrintAtStart = typeof peakListFingerprint === 'function' ? peakListFingerprint() : null;
const lambdaAtStart = getWavelength();
const tthErrorAtStart = getTthError();
const reportPeaks = peaksAtStart.filter(p => p.tth >= tthMinVal && p.tth <= tthMaxVal);

if (reportPeaks.length === 0) {
     showStatus("No peaks selected in the current 2-theta range for the report.", 'info');
     return;
}

// Safeguard: Ensure every solution being reported has undergone space group analysis
if (spaceGroupData) {
    solutionsToReport.forEach(sol => {
        if (!sol.analysis) {
            // The analysis can throw. Outside the try below that rejected
            // this async function: no report, and not a word on screen. A
            // solution without one is reported without it (see the
            // `else` of `if (sol.analysis)` further down).
            try {
                sol.analysis = analyzeSystematicAbsences(
                    sol,
                    reportPeaks,
                    spaceGroupData,
                    lambdaAtStart,
                    tthErrorAtStart,
                    tthMaxVal,
                    getImpurityPeaks(),
                    tthMinVal
                );
            } catch (err) {
                console.warn('Absence analysis failed for the report:', err);
                sol.analysis = null;
            }
        }
    });
}

pdfReportBusy = true;
ui.reportButton.textContent = 'Generating...';
ui.reportButton.disabled = true;
document.body.style.cursor = 'wait';

try {
    // One frame, so the label and the wait cursor are painted: everything
    // below runs without yielding.
    await new Promise(resolve => setTimeout(resolve, 0));
    const { jsPDF } = window.jspdf;
    // The standard PDF fonts are WinAnsi (cp1252). ONE character outside it
    // switches jsPDF to a two-byte encoding for the whole string, which the
    // viewer then shows letter-spaced with the character lost: "Class: P2₁/c"
    // printed as "C l a s s :  P 2 • / c", a Greek or Cyrillic file name as
    // noise. Every string written to the report goes through this first.
    const PDF_TEXT_MAP = { 'α': 'alpha', 'β': 'beta', 'γ': 'gamma', 'θ': 'theta', 'λ': 'lambda', 'σ': 'sigma', 'Δ': 'Delta',
        '≡': '=', '−': '-', '≤': '<=', '≥': '>=', '→': '->', '⁻': '-', '√': 'sqrt', '≈': '~', '∞': 'inf' };
    const pdfText = (value) => String(value ?? '')
        .replace(/[\u2080-\u2089]/g, d => String(d.charCodeAt(0) - 0x2080))          // subscript digits
        .replace(/[\u2070\u2074-\u2079]/g, d => String(d.charCodeAt(0) === 0x2070 ? 0 : d.charCodeAt(0) - 0x2070))
        .replace(/[^\x09\x0a\x0d\x20-\x7e\u00a0-\u00ff\u2013\u2014\u2018\u2019\u201c\u201d\u2022\u2026]/g,
                 ch => Object.hasOwn(PDF_TEXT_MAP, ch) ? PDF_TEXT_MAP[ch] : '?');
    const pdfSafe = (value) => Array.isArray(value) ? value.map(pdfSafe) : (typeof value === 'string' ? pdfText(value) : value);
    const doc = new jsPDF({
        orientation: 'p',
        unit: 'mm',
        format: 'a4'
    });
    // One choke point for everything the report writes or measures.
    {
        const rawText = doc.text.bind(doc), rawSplit = doc.splitTextToSize.bind(doc);
        doc.text = (text, ...rest) => { rawText(pdfSafe(text), ...rest); return doc; };
        doc.splitTextToSize = (text, ...rest) => rawSplit(pdfSafe(text), ...rest);
    }

    const margin = 15;
    let yPos = 20;
    const pdfWidth = doc.internal.pageSize.getWidth();
    const lambda = lambdaAtStart;
    const _activeKa2Preset = (typeof getActiveKa2Preset === 'function') ? getActiveKa2Preset() : null;
    const lambdaKa1 = _activeKa2Preset ? _activeKa2Preset.ka1 : null;
    const lambdaKa2 = _activeKa2Preset ? _activeKa2Preset.ka2 : null;
    const tthError = tthErrorAtStart;
        
    const FONT = {
        TITLE: 'helvetica',
        LABEL: 'helvetica',
        DATA: 'courier'
    };
    const SIZE = {
        TITLE: 18,
        H1: 14,
        H2: 12,
        BODY: 9,
        TABLE_HEADER: 8,
        TABLE_BODY: 8,
        SMALL: 7
    };

    // header
    const now = new Date();
    const timestamp = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')} ${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(now.getSeconds()).padStart(2, '0')}`;
    const versionInfo = APP_VERSION_LABEL;
    // Where the program ran, without what identifies the user's machine: a
    // copy opened from disk wrote its whole local path, user name included,
    // into a report meant to be passed on. Query and fragment are left out.
    const loc = window.location || {};
    const programURL = loc.protocol === 'file:' ? '(local copy)' : `${loc.origin || ''}${loc.pathname || ''}`;
    // A long URL or file name is wrapped, not run off the right edge.
    const headerValue = (text) => {
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY);
        const lines = doc.splitTextToSize(String(text), pdfWidth - 2 * margin - 25);
        lines.forEach((line, i) => doc.text(line, margin + 25, yPos + i * 4));
        yPos += 4 * Math.max(0, lines.length - 1);
    };

    doc.setFont(FONT.TITLE, 'bold').setFontSize(SIZE.TITLE).text('Brutus - Powder Indexing Report', pdfWidth / 2, yPos, { align: 'center' });
    yPos += 10;

    doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.BODY);
    doc.text(`Generated:`, margin, yPos);
    doc.setFont(FONT.DATA, 'normal').text(timestamp, margin + 25, yPos);
    yPos += 5;

    doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.BODY);
    doc.text(`URL:`, margin, yPos);
    headerValue(programURL);
    yPos += 5;

    doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.BODY);
    doc.text(`Version:`, margin, yPos);
    doc.setFont(FONT.DATA, 'normal').text(versionInfo, margin + 25, yPos);
    yPos += 5;
        
    doc.setFont(FONT.LABEL, 'normal').text(`Data File:`, margin, yPos);
    // Read the variable, not the DOM. The filename now lives in a chip with
    // sibling nodes (size, clear button), so textContent would drag "248 KB"
    // into the report's Data file line.
    headerValue(loadedFileName || '');
    yPos += 10;
      
    // Temporarily restyle the chart for print/report visibility: dark high-contrast
    // trace, thicker lines/ticks, and larger axis title and tick fonts.
    const ds = xrdChart.data.datasets;
    const savedStyles = {
        ds0BorderColor: ds[0].borderColor,
        ds0PointBg: ds[0].pointBackgroundColor,
        ds0BorderWidth: ds[0].borderWidth,
        ds0PointRadius: ds[0].pointRadius,
        ds1BarThickness: ds[1].barThickness,
        ds1Bg: ds[1].backgroundColor,
        ds2BarThickness: ds[2].barThickness,
        ds2Bg: ds[2].backgroundColor,
        ds3BarThickness: ds[3].barThickness,
        ds3Bg: ds[3].backgroundColor,
        ds4BorderColor: ds[4].borderColor,
        ds4BorderWidth: ds[4].borderWidth,
        xTitleFont: { ...(xrdChart.options.scales.x.title.font || {}) },
        xTitleColor: xrdChart.options.scales.x.title.color,
        xTickFont: { ...(xrdChart.options.scales.x.ticks.font || {}) },
        xTickColor: xrdChart.options.scales.x.ticks.color,
        xGridColor: xrdChart.options.scales.x.grid.color,
        yTitleFont: { ...(xrdChart.options.scales.y.title.font || {}) },
        yTitleColor: xrdChart.options.scales.y.title.color,
        yTickFont: { ...(xrdChart.options.scales.y.ticks.font || {}) },
        yTickColor: xrdChart.options.scales.y.ticks.color,
        yGridColor: xrdChart.options.scales.y.grid.color,
        // On-screen aids drawn by plugins (js/chart/chart.js): the amber band
        // of the selected table row and the dashed snap guide. They used to
        // be printed into the report figure.
        selectedPeakTth: xrdChart.$selectedPeakTth,
        snapTth: xrdChart.$snapTth,
    };
    let imgData;
    try {
        xrdChart.$selectedPeakTth = undefined;
        xrdChart.$snapTth = undefined;
        // A hover left on the plot (the mouse was over it when the report was
        // asked for from the keyboard or the menu) would print its tooltip and
        // the dashed cursor line into the figure. The next pointer move
        // brings the hover back, so it is not restored.
        if (typeof xrdChart.setActiveElements === 'function') xrdChart.setActiveElements([]);
        if (xrdChart.tooltip && typeof xrdChart.tooltip.setActiveElements === 'function') {
            xrdChart.tooltip.setActiveElements([], { x: 0, y: 0 });
        }
        ds[0].borderColor = '#111827';
        ds[0].pointBackgroundColor = '#111827';
        ds[0].borderWidth = 1.4;
        ds[0].pointRadius = 0;
        ds[1].barThickness = 2;
        ds[1].backgroundColor = '#dc2626';
        ds[2].barThickness = 2;
        ds[2].backgroundColor = '#2563eb';
        ds[3].barThickness = 2;
        ds[3].backgroundColor = '#0f766e';
        ds[4].borderColor = '#92400e';
        ds[4].borderWidth = 1.6;
        xrdChart.options.scales.x.title.font = { size: 18, weight: 'bold' };
        xrdChart.options.scales.x.title.color = '#111827';
        xrdChart.options.scales.x.ticks.font = { size: 15 };
        xrdChart.options.scales.x.ticks.color = '#111827';
        xrdChart.options.scales.x.grid.color = '#374151';
        xrdChart.options.scales.y.title.font = { size: 18, weight: 'bold' };
        xrdChart.options.scales.y.title.color = '#111827';
        xrdChart.options.scales.y.ticks.font = { size: 15 };
        xrdChart.options.scales.y.ticks.color = '#111827';
        xrdChart.options.scales.y.grid.color = '#374151';
        xrdChart.update('none');
        imgData = xrdChart.toBase64Image('image/png', 1.0);
    } finally {
        ds[0].borderColor = savedStyles.ds0BorderColor;
        ds[0].pointBackgroundColor = savedStyles.ds0PointBg;
        ds[0].borderWidth = savedStyles.ds0BorderWidth;
        ds[0].pointRadius = savedStyles.ds0PointRadius;
        ds[1].barThickness = savedStyles.ds1BarThickness;
        ds[1].backgroundColor = savedStyles.ds1Bg;
        ds[2].barThickness = savedStyles.ds2BarThickness;
        ds[2].backgroundColor = savedStyles.ds2Bg;
        ds[3].barThickness = savedStyles.ds3BarThickness;
        ds[3].backgroundColor = savedStyles.ds3Bg;
        ds[4].borderColor = savedStyles.ds4BorderColor;
        ds[4].borderWidth = savedStyles.ds4BorderWidth;
        xrdChart.options.scales.x.title.font = savedStyles.xTitleFont;
        xrdChart.options.scales.x.title.color = savedStyles.xTitleColor;
        xrdChart.options.scales.x.ticks.font = savedStyles.xTickFont;
        xrdChart.options.scales.x.ticks.color = savedStyles.xTickColor;
        xrdChart.options.scales.x.grid.color = savedStyles.xGridColor;
        xrdChart.options.scales.y.title.font = savedStyles.yTitleFont;
        xrdChart.options.scales.y.title.color = savedStyles.yTitleColor;
        xrdChart.options.scales.y.ticks.font = savedStyles.yTickFont;
        xrdChart.options.scales.y.ticks.color = savedStyles.yTickColor;
        xrdChart.options.scales.y.grid.color = savedStyles.yGridColor;
        xrdChart.$selectedPeakTth = savedStyles.selectedPeakTth;
        xrdChart.$snapTth = savedStyles.snapTth;
        xrdChart.update('none');
    }
    const imgProps = doc.getImageProperties(imgData);
    const availableWidth = pdfWidth - 2 * margin;
    const pdfHeight = doc.internal.pageSize.getHeight();
    const availableHeight = pdfHeight - yPos - margin - 5; 
    const scale = Math.min(availableWidth / imgProps.width, availableHeight / imgProps.height);
    const drawWidth = imgProps.width * scale;
    const drawHeight = imgProps.height * scale;
    const drawX = margin + (availableWidth - drawWidth) / 2; 
    doc.addImage(imgData, 'PNG', drawX, yPos, drawWidth, drawHeight);

    // Parameters
    doc.addPage();
    yPos = 20;

    doc.setFont(FONT.LABEL, 'bold').setFontSize(SIZE.H1).text('Indexing Parameters', margin, yPos);
    yPos += 8;

    // The parameters of the LAST RUN (lastRunParameters, set when its search
    // started), not the controls as they stand now: a field changed after the
    // run used to change what the report said the run had used. With no run
    // on record (a project saved before this was kept, or solutions that were
    // never searched for in this session) the current settings are printed,
    // and said to be.
    const presetText = ui.wavelengthPreset.options[ui.wavelengthPreset.selectedIndex].text;
    const currentParameters = {
        radiation: presetText,
        wavelength: lambdaAtStart,
        maxVolume: getMaxVolume(),
        tthError: tthErrorAtStart,
        impurityPeaks: getImpurityPeaks(),
        refineZero: !!ui.refineZeroCheckbox.checked,
        ka2Stripped: getActiveKa2Preset() ? !!ui.stripKa2Checkbox.checked : null,
        minPeak: ui.peakThresholdValue.textContent,
        prominence: ui.peakProminenceValue ? ui.peakProminenceValue.textContent : '0',
        tthMin: tthMinVal,
        tthMax: tthMaxVal
    };
    const runParameters = (typeof lastRunParameters !== 'undefined' && lastRunParameters) ? lastRunParameters : null;
    const rp = runParameters || currentParameters;
    const fin = (v, digits) => Number.isFinite(v) ? (digits === undefined ? String(v) : v.toFixed(digits)) : '-';
    doc.setFont(FONT.LABEL, 'italic').setFontSize(SIZE.SMALL);
    if (runParameters) {
        const when = runParameters.started ? new Date(runParameters.started) : null;
        const stamp = when && !Number.isNaN(when.getTime())
            ? `${when.getFullYear()}-${String(when.getMonth() + 1).padStart(2, '0')}-${String(when.getDate()).padStart(2, '0')} ` +
              `${String(when.getHours()).padStart(2, '0')}:${String(when.getMinutes()).padStart(2, '0')}` : '';
        doc.text(`As used by the last indexing run${stamp ? ' (started ' + stamp + ')' : ''}` +
                 (Number.isFinite(runParameters.peaksUsed) ? `, on ${runParameters.peaksUsed} peaks.` : '.'), margin, yPos);
    } else {
        doc.text('No indexing run is on record for these solutions: the current settings are shown.', margin, yPos);
    }
    yPos += 2;
    const paramData = [
        { label: 'Radiation:', value: rp.radiation || '' },
        { label: 'Max Volume (A^3):', value: fin(rp.maxVolume) },
        { label: 'Wavelength (A):', value: fin(rp.wavelength, 5) },
        { label: 'Tolerance (2theta):', value: fin(rp.tthError) },
        { label: 'Ka2 Stripped:', value: rp.ka2Stripped == null ? 'N/A' : (rp.ka2Stripped ? 'True' : 'False') },
        { label: 'Impurity Peaks:', value: fin(rp.impurityPeaks) },
        { label: 'Min Peak (%):', value: rp.minPeak || '-' },
        { label: 'Prominence (%):', value: rp.prominence || '-' },
        { label: 'Refine Zero:', value: rp.refineZero ? 'True' : 'False' },
        { label: '2theta Min (deg):', value: fin(rp.tthMin, 2) },
        { label: '2theta Max (deg):', value: fin(rp.tthMax, 2) },
    ];
    // What has been changed since that run. The peak table and the line lists
    // further down are computed from the peak list and the settings as they
    // are NOW, so a difference here is something the reader has to know.
    const changedSinceRun = [];
    if (runParameters) {
        const differs = (a, b, tol) => Number.isFinite(a) && Number.isFinite(b) ? Math.abs(a - b) > tol : a !== b;
        if (differs(runParameters.wavelength, currentParameters.wavelength, 1e-6)) changedSinceRun.push(`wavelength (now ${currentParameters.wavelength.toFixed(5)} A)`);
        if (differs(runParameters.tthError, currentParameters.tthError, 1e-9)) changedSinceRun.push(`2theta tolerance (now ${currentParameters.tthError})`);
        if (differs(runParameters.tthMin, currentParameters.tthMin, 5e-3) || differs(runParameters.tthMax, currentParameters.tthMax, 5e-3)) {
            changedSinceRun.push(`2theta range (now ${currentParameters.tthMin.toFixed(2)}-${currentParameters.tthMax.toFixed(2)})`);
        }
        if (differs(runParameters.impurityPeaks, currentParameters.impurityPeaks, 0)) changedSinceRun.push(`impurity peaks (now ${currentParameters.impurityPeaks})`);
        if (differs(runParameters.maxVolume, currentParameters.maxVolume, 1e-9)) changedSinceRun.push(`max volume (now ${currentParameters.maxVolume})`);
        if (runParameters.refineZero !== currentParameters.refineZero) changedSinceRun.push(`refine zero (now ${currentParameters.refineZero ? 'on' : 'off'})`);
        if (runParameters.ka2Stripped !== undefined && runParameters.ka2Stripped !== currentParameters.ka2Stripped) {
            changedSinceRun.push(`Ka2 stripping (now ${currentParameters.ka2Stripped == null ? 'not applicable' : currentParameters.ka2Stripped ? 'on' : 'off'})`);
        }
        if (Number.isFinite(runParameters.peaksPicked) && runParameters.peaksPicked !== peaksAtStart.length) changedSinceRun.push(`peak list (${runParameters.peaksPicked} peaks then, ${peaksAtStart.length} now)`);
        // The same count is not the same list: a moved, replaced or re-flagged
        // peak shows only in the fingerprint (js/peaks/peak-table.js). Runs
        // recorded before it was kept have none, and are not second-guessed.
        else if (typeof runParameters.peakList === 'string' && peakListPrintAtStart !== null &&
                 runParameters.peakList !== peakListPrintAtStart) changedSinceRun.push('peak list (positions or Ka2 flags edited)');
    }
    // The GPU search settings the last run used (captured when it started),
    // on rows of their own. They used to be printed only in the summary line.
    if (lastGpuRunSettings) {
        if (paramData.length % 2) paramData.push({ label: '', value: '' });
        paramData.push(
            { label: 'HKL (%/unknown):', value: String(lastGpuRunSettings.perUnknown) },
            { label: 'Depth:', value: String(lastGpuRunSettings.depth) },
            { label: 'FoM Tolerance:', value: String(lastGpuRunSettings.fom) },
            { label: 'Candidates:', value: Number(lastGpuRunSettings.candidates).toLocaleString('en-US') });
    }

    const col1X = margin;
    const col2X = margin + 85;
    const labelWidth = 35;

    paramData.forEach((item, index) => {
        const isCol1 = index % 2 === 0;
        const x = isCol1 ? col1X : col2X;
        if (isCol1) yPos += 5;
        
        doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.BODY).text(item.label, x, yPos);
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY).text(String(item.value), x + labelWidth, yPos);
    });
    yPos += 7;
    if (changedSinceRun.length) {
        doc.setFont(FONT.LABEL, 'italic').setFontSize(SIZE.SMALL);
        doc.splitTextToSize('Changed since that run: ' + changedSinceRun.join('; ') +
            '. The peak table and the calculated lines below use the current values.', pdfWidth - 2 * margin).forEach(line => {
            doc.text(line, margin, yPos);
            yPos += 3.5;
        });
        yPos += 2;
    }
    // (No "Systems Searched" line: the per-system table below lists them.)

    doc.setDrawColor(200); doc.line(margin, yPos, pdfWidth - margin, yPos); yPos += 8;

    doc.setFont(FONT.LABEL, 'bold').setFontSize(SIZE.H1).text('Indexing Solutions Summary', margin, yPos); yPos += 8;
          
    // Per-system breakdown of the last run: basis, peaks, trials searched /
    // planned, candidates refined, time, and a note (truncated, skipped,
    // stopped...). Fixed-width rows in the data font (Courier), so the
    // columns line up without a table layout. The run totals follow it; the
    // search settings are in the parameter block above, so the old one-line
    // summary that repeated all of this is gone.
    const hasSystemRows = Array.isArray(lastSystemSearchStats) && lastSystemSearchStats.length;
    if (hasSystemRows) {
        const rows = formatSystemSearchStats(lastSystemSearchStats);
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.SMALL);
        rows.forEach((row, i) => {
            if (yPos > 280) { doc.addPage(); yPos = 20; }
            doc.setFont(FONT.DATA, i === 0 ? 'bold' : 'normal');
            doc.text(row, margin, yPos);
            yPos += 3.5;
        });
    }
    if (lastRunTotals) {
        const n = (v) => Math.round(v).toLocaleString('en-US');
        const t = lastRunTotals;
        let line = (t.total !== null && t.total > 0)
            ? `Trials: ${n(t.done)} / ${n(t.total)} (${fmtSearchedPercent(Math.min(1, t.done / t.total))})`
            : `Trials: ${n(t.done)}${t.total === null ? ' (CPU)' : ''}`;
        line += `    Time: ${t.time}`;
        if (t.failures && t.failures.length) line += `    INCOMPLETE: ${t.failures.join(' ')}`;
        if (hasSystemRows) yPos += 1.5;
        doc.setFont(FONT.DATA, 'bold').setFontSize(SIZE.SMALL);
        // Wrapped: an INCOMPLETE message can be longer than the page.
        doc.splitTextToSize(line, pdfWidth - 2 * margin).forEach(l => {
            if (yPos > 280) { doc.addPage(); yPos = 20; }
            doc.text(l, margin, yPos);
            yPos += 3.5;
        });
    }
    if (hasSystemRows || lastRunTotals) yPos += 4;
          
    // The first REPORTED solution: a single-solution report used to label the
    // columns with the n of whichever solution headed the list on screen.
    const first_sol_n_20 = (solutionsToReport.length > 0 && solutionsToReport[0].n_20) ? solutionsToReport[0].n_20 : Math.min(20, reportPeaks.length);
    // Also repeated at the top of a new page.
    const summaryHeader = () => {
        doc.setFont(FONT.LABEL, 'bold').setFontSize(SIZE.TABLE_HEADER);
        doc.text('Sys', margin, yPos);
        doc.text(`M(${first_sol_n_20})`, margin + 15, yPos);
        doc.text(`F(${first_sol_n_20})`, margin + 30, yPos);
        doc.text('Volume(A^3)', margin + 45, yPos);
        doc.text('Parameters', margin + 75, yPos);
        yPos += 5;
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.TABLE_BODY);
    };
    summaryHeader();
    // The volume with its standard uncertainty (sol.errors.s_V, A^3) when the
    // refinement gave one, written like the cell edges; otherwise as before.
    const volumeText = (sol) => {
        const sV = sol.errors ? sol.errors.s_V : undefined;
        return (Number.isFinite(sV) && sV > 0) ? formatWithError(sol.volume, sV) : sol.volume.toFixed(2);
    };
    // Same lattice as another listed cell, both kept by the final sieve (the
    // lower-symmetry one fits more than twice as well): [=xxxx] names the other.
    const pairMark = (sol) => {
        const others = [...(sol._symAltOf || []), ...(sol._symAlt || [])];
        return others.length ? `  [=${others.map(o => o.system.substring(0, 4)).join(',')}]` : '';
    };
    let anyPairMark = false;
    // Parameters, then the mark: on the same line if it fits, else below.
    const paramsWithMark = (text, mark) => {
        if (mark && doc.getTextWidth(text + mark) > pdfWidth - 2 * margin - 75) {
            doc.text(text, margin + 75, yPos);
            yPos += 4;
            doc.text(mark.trim(), margin + 75, yPos);
        } else doc.text(text + mark, margin + 75, yPos);
    };
    solutionsToReport.forEach(sol => {
        let paramStr = '';
        const p = sol.errors || {};
        const mark = pairMark(sol);
        if (mark) anyPairMark = true;
        // Room for the whole entry: a triclinic one takes two lines, and the
        // pair mark may need one more. Checking for one line put the last of
        // them into the bottom margin.
        const entryHeight = (sol.system === 'triclinic' ? 10 : 5) + (mark ? 4 : 0);
        if (yPos + entryHeight > 285) { doc.addPage(); yPos = 20; summaryHeader(); }
        switch (sol.system) {
             case 'cubic': paramStr = `a=${formatWithError(sol.a, p.s_a)}`; break;
             case 'tetragonal': paramStr = `a=${formatWithError(sol.a, p.s_a)}, c=${formatWithError(sol.c, p.s_c)}`; break;
             case 'hexagonal': paramStr = `a=${formatWithError(sol.a, p.s_a)}, c=${formatWithError(sol.c, p.s_c)}`; break;
             case 'orthorhombic': paramStr = `a=${formatWithError(sol.a, p.s_a)}, b=${formatWithError(sol.b, p.s_b)}, c=${formatWithError(sol.c, p.s_c)}`; break;
             case 'monoclinic': paramStr = `a=${formatWithError(sol.a, p.s_a)}, b=${formatWithError(sol.b, p.s_b)}, c=${formatWithError(sol.c, p.s_c)}, beta=${formatWithError(sol.beta, p.s_beta)}`; break;
             case 'triclinic': 
                paramStr = `a=${formatWithError(sol.a, p.s_a)}, b=${formatWithError(sol.b, p.s_b)}, c=${formatWithError(sol.c, p.s_c)}`;
                doc.text(sol.system.substring(0,4) + (sol.lattice === 'R' ? ' R' : ''), margin, yPos);
                doc.text(sol.m20.toFixed(2), margin + 15, yPos);
                doc.text((sol.fN_20 || 0).toFixed(2), margin + 30, yPos);
                doc.text(volumeText(sol), margin + 45, yPos);
                doc.text(paramStr, margin + 75, yPos);
                yPos += 5; 
                paramStr = `al=${formatWithError(sol.alpha, p.s_alpha)}, be=${formatWithError(sol.beta, p.s_beta)}, ga=${formatWithError(sol.gamma, p.s_gamma)}`;
                paramsWithMark(paramStr, mark);
                yPos += 5;
                return; 
        }
        doc.text(sol.system.substring(0,4) + (sol.lattice === 'R' ? ' R' : ''), margin, yPos);
        doc.text(sol.m20.toFixed(2), margin + 15, yPos);
        doc.text((sol.fN_20 || 0).toFixed(2), margin + 30, yPos);
        doc.text(volumeText(sol), margin + 45, yPos);
        paramsWithMark(paramStr, mark);
        yPos += 5;
    });
    if (anyPairMark) {
        if (yPos > 280) { doc.addPage(); yPos = 20; }
        doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL);
        doc.text('[=xxxx] The same lattice is also listed as a xxxx cell. The lower-symmetry description fits more than twice', margin, yPos); yPos += 3.5;
        doc.text('as well (M20); both are kept so that you can choose between them.', margin, yPos); yPos += 3.5;
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.TABLE_BODY);
    }

    // ------------------------------------------------------------------
    // SPACE-GROUP DETERMINATION BLOCK
    //
    // Reproduces the Space Group MC's verdict from the fields it stamped on
    // the solution. The report deliberately performs NO ranking of its own:
    // the two used to disagree because they answered different questions
    // (likelihood ratio over merged extinction CLASSES, each with its own
    // refit, versus a violation tally over individual SETTINGS judged
    // against one extinction-blind cell) on different data (the MC excludes
    // Ka2-suspect peaks; the report's analysis does not) from different
    // candidate pools (the report's is pre-filtered by the centering test,
    // the MC's is not, on purpose).
    //
    // Nothing here recomputes: if a value was not produced by an MC run it
    // is not shown, and the absence of a determination is stated plainly.
    const writeSgVerdict = (sol) => {
        const wrap = (text, x, size, style) => {
            doc.setFont(FONT.DATA, style || 'normal').setFontSize(size);
            doc.splitTextToSize(text, pdfWidth - x - margin).forEach(l => {
                if (yPos > 280) { doc.addPage(); yPos = 20; }
                doc.text(l, x, yPos);
                yPos += (size <= SIZE.SMALL) ? 3.5 : 4;
            });
        };

        if (yPos > 258) { doc.addPage(); yPos = 20; }
        doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.H2)
           .text('Space Group Determination:', margin, yPos);
        yPos += 6;

        // A space group the user attached (Solution -> Explore Space Group or Convert).
        const chosenGroups = solutionSGs(sol);
        if (chosenGroups.length) {
            chosenGroups.forEach((g, i) => {
                wrap(`${chosenGroups.length > 1 ? `Space group ${i + 1} of ${chosenGroups.length}` : 'Selected space group'}: ${g.label}`, margin + 5, SIZE.BODY, 'bold');
                if (g.hall) wrap(`Hall symbol: ${g.hall}`, margin + 5, SIZE.BODY);
                if (g.source) wrap(`Source: ${g.source}.`, margin + 5, SIZE.BODY);
            });
            if (sol.convertedFrom) {
                const f = sol.convertedFrom;
                wrap(`Cell converted from the ${f.system} cell a ${Number(f.a).toFixed(4)}, b ${Number(f.b ?? f.a).toFixed(4)}, c ${Number(f.c ?? f.a).toFixed(4)} (${f.group}; ${f.relation}; axes ${f.basis}). M(20) is that of the parent cell.`, margin + 5, SIZE.BODY);
            }
            yPos += 2;
        }

        if (!sol.sgClass) {
            if (chosenGroups.length) { yPos += 2; return; }
            wrap('No space-group determination was performed for this cell. The list below states ' +
                 'which settings the observed absences are compatible with; it does not choose ' +
                 'between them. Run Solution > Test Space Group on this solution to compare the extinction ' +
                 'classes as hypotheses, then add the result as a solution to have it appear here.',
                 margin + 5, SIZE.BODY, 'italic');
            yPos += 3;
            return;
        }

        wrap(`Class: ${sol.sgClass}`, margin + 5, SIZE.BODY, 'bold');
        if (sol.sgMembers && sol.sgMembers.length) {
            wrap(`Space groups in this class: ${sol.sgMembers.join(', ')}`, margin + 5, SIZE.BODY);
        }
        if (sol.sgConditions && sol.sgConditions.length) {
            wrap(`Reflection conditions: ${sol.sgConditions.join(' ; ')}`, margin + 5, SIZE.BODY);
        }

        // The margin, in the MC's own units, with the decisiveness verdict
        // spelled out. A cell taken from a row that was in a tie is not a
        // determination, and the report must not let the bold class name
        // above imply that it was.
        const marg = sol.sgMargin;
        const decisiveNats = BRUTUS_LIMITS.absences.decisiveNats;
        if (Number.isFinite(marg)) {
            const odds = Math.exp(Math.min(30, marg));
            if (marg >= decisiveNats) {
                wrap(`Margin: ${marg.toFixed(1)} nats ahead of the runner-up ` +
                     `(about ${odds.toPrecision(2)}:1).`, margin + 5, SIZE.BODY);
            } else {
                doc.setTextColor(150, 60, 0);
                wrap(`NOT DECISIVE: ${sgMarginSummary(marg).text}` +
                     `${marg >= 0 ? ` (about ${odds.toPrecision(2)}:1)` : ''}, below the ${decisiveNats.toFixed(1)}-nat ` +
                     `threshold. The absences in this pattern do not separate this class from the ` +
                     `next one; the cell below is refined under this hypothesis, not proof of it.`,
                     margin + 5, SIZE.BODY);
                doc.setTextColor(0, 0, 0);
            }
        } else if (marg === Infinity) {
            wrap('Margin: the only class the data do not contradict.', margin + 5, SIZE.BODY);
        } else if (marg === -Infinity || marg === null) {
            // null: no other surviving class was refined to the same depth
            // (Refine top too small, say), so no margin exists. Said, not left out: a missing
            // line here read as if the class had been determined.
            doc.setTextColor(150, 60, 0);
            wrap(`NOT DECISIVE: ${sgMarginSummary(marg).text}.`, margin + 5, SIZE.BODY);
            doc.setTextColor(0, 0, 0);
        }

        const ev = sol.sgEvidence;
        if (ev) {
            const bits = [];
            if (Number.isFinite(ev.clean) && Number.isFinite(ev.informative)) {
                bits.push(`${ev.clean}/${ev.informative} forbidden lines clean`);
            }
            if (Number.isFinite(ev.hardViolations)) {
                // After the impurity allowance, the count that ranked the class;
                // cells added before it was kept fall back to the raw count.
                const hardEff = Number.isFinite(ev.hardAfterAllowance) ? ev.hardAfterAllowance : ev.hardViolations;
                const covered = ev.hardViolations - hardEff;
                bits.push(`${hardEff} hard violation(s)` +
                          (covered > 0 ? ` (${covered} more within the impurity allowance)` : '') +
                          (ev.softViolations ? ` (+${ev.softViolations} soft)` : ''));
            }
            if (Number.isFinite(ev.unindexed)) bits.push(`${ev.unindexed} unindexed peak(s)`);
            if (bits.length) wrap(`Evidence: ${bits.join(', ')}.`, margin + 5, SIZE.BODY);

            // How the number was arrived at matters as much as the number.
            const how = [];
            how.push(ev.wilson
                ? 'absences weighted per reflection (Wilson |E|^2)'
                : 'absences weighted uniformly (no intensity weighting)');
            if (Number.isFinite(ev.pHat)) how.push(`p(line observed) = ${(ev.pHat * 100).toFixed(0)}%`);
            how.push(ev.mode === 'mc'
                ? 'cell refined by Monte-Carlo under this hypothesis'
                : 'cell refined by least squares only (stage 1; not directly comparable with fully refined classes)');
            wrap(`Method: ${how.join('; ')}.`, margin + 5, SIZE.SMALL, 'italic');
        }
        if (Number.isFinite(sol.sgScore)) {
            wrap(`Log-odds score: ${sol.sgScore.toFixed(2)} nats (relative; only differences are meaningful).`,
                 margin + 5, SIZE.SMALL, 'italic');
        }
        yPos += 3;
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY);
    };

    // Detailed Solution 
    solutionsToReport.forEach((sol, solIndex) => {
        doc.addPage(); yPos = 20;
        
        doc.setFont(FONT.LABEL, 'bold').setFontSize(SIZE.H1); 
        doc.text(`Details for Solution #${solIndex + 1}: ${sol.system}${sol.lattice === 'R' ? ' (R lattice, hexagonal axes)' : ''}`, margin, yPos); 
        yPos += 8; 
        
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY); 
        const p = sol.errors || {};
        const paramLines = [];
        
        switch (sol.system) {
            case 'cubic':
                paramLines.push({ label: 'a', value: `= ${formatWithError(sol.a, p.s_a)} A` });
                break;
            case 'tetragonal':
                paramLines.push({ label: 'a', value: `= ${formatWithError(sol.a, p.s_a)} A` });
                paramLines.push({ label: 'c', value: `= ${formatWithError(sol.c, p.s_c)} A` });
                break;
            case 'hexagonal':
                paramLines.push({ label: 'a', value: `= ${formatWithError(sol.a, p.s_a)} A` });
                paramLines.push({ label: 'c', value: `= ${formatWithError(sol.c, p.s_c)} A` });
                break;
            case 'orthorhombic':
                paramLines.push({ label: 'a', value: `= ${formatWithError(sol.a, p.s_a)} A` });
                paramLines.push({ label: 'b', value: `= ${formatWithError(sol.b, p.s_b)} A` });
                paramLines.push({ label: 'c', value: `= ${formatWithError(sol.c, p.s_c)} A` });
                break;
            case 'monoclinic':
                paramLines.push({ label: 'a', value: `= ${formatWithError(sol.a, p.s_a)} A` });
                paramLines.push({ label: 'b', value: `= ${formatWithError(sol.b, p.s_b)} A` });
                paramLines.push({ label: 'c', value: `= ${formatWithError(sol.c, p.s_c)} A` });
                paramLines.push({ label: 'beta', value: `= ${formatWithError(sol.beta, p.s_beta)} deg` });
                break;
            case 'triclinic':
                paramLines.push({ label: 'a', value: `= ${formatWithError(sol.a, p.s_a)} A` });
                paramLines.push({ label: 'b', value: `= ${formatWithError(sol.b, p.s_b)} A` });
                paramLines.push({ label: 'c', value: `= ${formatWithError(sol.c, p.s_c)} A` });
                paramLines.push({ label: 'alpha', value: `= ${formatWithError(sol.alpha, p.s_alpha)} deg` });
                paramLines.push({ label: 'beta', value: `= ${formatWithError(sol.beta, p.s_beta)} deg` });
                paramLines.push({ label: 'gamma', value: `= ${formatWithError(sol.gamma, p.s_gamma)} deg` });
                break;
        }
        
        paramLines.push({ label: 'Volume', value: `= ${volumeText(sol)} A^3` });
    
        if (sol.zero_correction !== undefined) { 
            paramLines.push({ label: 'Zero Error (2theta)', value: `= ${formatWithError(sol.zero_correction, p.s_zero)} deg` });
        }
        
        const n_20_pdf = sol.n_20 || Math.min(20, reportPeaks.length);
        paramLines.push({ label: `M(${n_20_pdf})`, value: `= ${sol.m20.toFixed(2)}` });
        paramLines.push({ label: `F(${n_20_pdf})`, value: `= ${(sol.fN_20 || 0).toFixed(2)}` });

        const n_all_pdf = sol.n_all || reportPeaks.length;
        paramLines.push({ label: `M(${n_all_pdf})`, value: `= ${(sol.m_all || 0).toFixed(2)}` });
        paramLines.push({ label: `F(${n_all_pdf})`, value: `= ${(sol.fN_all || 0).toFixed(2)}` });
                 
        const longestLabelWidth = Math.max(...paramLines.map(line => doc.getTextWidth(line.label)));
        const labelEndX = margin + longestLabelWidth;
        const dataStartX = labelEndX + 2; 
    
        paramLines.forEach(line => {
            doc.text(line.label, labelEndX, yPos, { align: 'right' });
            doc.text(line.value, dataStartX, yPos);
            yPos += 4;
        });
    
        yPos += 3; 

        if (sol.analysis && sol.analysis.centering) {
            doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.H2).text(`Lattice Centering:`, margin, yPos);
            doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY).text(sol.analysis.centering, margin + 42, yPos);
            yPos += 7;
        }

        if (yPos > 225) { doc.addPage(); yPos = 20; }

        try {
            const r = Math.PI / 180.0;
            const cellVolume = (cl) => {
                const ca = Math.cos(cl.alpha * r), cb = Math.cos(cl.beta * r), cg = Math.cos(cl.gamma * r);
                const term = Math.max(0, 1 - ca*ca - cb*cb - cg*cg + 2*ca*cb*cg);
                return (term > 0) ? (cl.a * cl.b * cl.c * Math.sqrt(term)) : 0;
            };

            const col1LabelEndX = margin + 15;
            const col1DataStartX = col1LabelEndX + 2;
            const col2LabelEndX = margin + 78;
            const col2DataStartX = col2LabelEndX + 2;

            const drawCellBlock = (title, cl, subtitle) => {
                doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.H2).text(title, margin, yPos);
                yPos += 5;
                if (subtitle) {
                    doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.SMALL);
                    doc.setTextColor(90, 90, 90);
                    doc.text(subtitle, margin, yPos);
                    doc.setTextColor(0, 0, 0);
                    yPos += 5;
                }

                const d = [
                    { label: 'a',     value: `= ${cl.a.toFixed(4)} A` },
                    { label: 'b',     value: `= ${cl.b.toFixed(4)} A` },
                    { label: 'c',     value: `= ${cl.c.toFixed(4)} A` },
                    { label: 'alpha', value: `= ${cl.alpha.toFixed(3)} deg` },
                    { label: 'beta',  value: `= ${cl.beta.toFixed(3)} deg` },
                    { label: 'gamma', value: `= ${cl.gamma.toFixed(3)} deg` }
                ];

                doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.TABLE_BODY);

                for (let i = 0; i < 3; i++) {
                    doc.text(d[i].label, col1LabelEndX, yPos, { align: 'right' });
                    doc.text(d[i].value, col1DataStartX, yPos);
                    doc.text(d[i + 3].label, col2LabelEndX, yPos, { align: 'right' });
                    doc.text(d[i + 3].value, col2DataStartX, yPos);
                    yPos += 4;
                }

                doc.text("Volume", col1LabelEndX, yPos, { align: 'right' });
                doc.text(`= ${cellVolume(cl).toFixed(2)} A^3`, col1DataStartX, yPos);
                yPos += 6;
            };

            const niggliResult = reduceToNiggliCell(sol);
            const nCell = niggliResult.cell;
            const nVol = cellVolume(nCell);

            const centeringStr = String((sol.analysis && sol.analysis.centering) || '').toUpperCase();
            let centeringKey = null;   
            for (const cType of ['F', 'I', 'R', 'A', 'B', 'C', 'P']) {
                if (centeringStr.includes(`(${cType})`)) { centeringKey = cType; break; }
            }

            let subtitle1, title1;
            if (centeringKey === 'P') {
                title1 = 'Reduced (Niggli) Cell:';
                subtitle1 = 'Krivy-Gruber reduction of the solved lattice metric. Lattice is primitive, so this IS the reduced (Niggli) cell.';
            } else if (centeringKey === null) {
                title1 = 'Standardised Conventional Cell:';
                subtitle1 = 'Krivy-Gruber reduction of the solved lattice metric. Centering undetermined, so no primitive cell is derived.';
            } else {
                title1 = 'Standardised Conventional Cell (centering not applied):';
                subtitle1 = `Krivy-Gruber reduction of the conventional basis only; the detected ${centeringKey}-centering is NOT applied, so this is not the reduced cell of the lattice.`;
            }

            drawCellBlock(title1, nCell, subtitle1);

            if (centeringKey && centeringKey !== 'P') {
                try {
                    const primResult = reduceToNiggliCell(sol, { centering: centeringKey });
                    const pCell = primResult.cell;
                    const pVol = cellVolume(pCell);
                    const ratio = (pVol > 0) ? (nVol / pVol) : 0;

                    drawCellBlock(
                        'Reduced (Niggli) Cell - primitive:',
                        pCell,
                        `Reduced cell of the ${centeringKey}-centered lattice, centering applied`
                            + (ratio > 0 ? `; volume is 1/${ratio.toFixed(0)} of the cell above.` : '.')
                    );

                    if (primResult.converged === false) {
                        doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.SMALL);
                        doc.setTextColor(180, 0, 0);
                        doc.text('Warning: reduction did not converge; cell above may not be fully reduced.', margin, yPos);
                        doc.setTextColor(0, 0, 0);
                        yPos += 5;
                    }
                } catch (ePrim) {
                    doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.SMALL);
                    doc.setTextColor(180, 0, 0);
                    doc.text(`Reduced (Niggli) cell could not be computed for ${centeringKey}-centering.`, margin, yPos);
                    doc.setTextColor(0, 0, 0);
                    yPos += 6;
                }
            }

            const symmetryOrder = { 'cubic': 6, 'hexagonal': 5, 'tetragonal': 4, 'orthorhombic': 3, 'monoclinic': 2, 'triclinic': 1 };
            const currentOrder = symmetryOrder[sol.system] || 1;
            const niggliSym = getSymmetry(nCell.a, nCell.b, nCell.c, nCell.alpha, nCell.beta, nCell.gamma, BRUTUS_LIMITS.symmetryTolerance);
            const detectedHigherSyms = [];
            
            if (symmetryOrder[niggliSym] > currentOrder) {
                detectedHigherSyms.push({
                    system: niggliSym,
                    note: `Metric: ${niggliSym}`,
                    cell: nCell
                });
            }
            
            const checkSystems = ['cubic', 'hexagonal', 'tetragonal', 'orthorhombic', 'monoclinic'];
            checkSystems.forEach(sys => {
                if (symmetryOrder[sys] > currentOrder) {
                    const equiv = generateEquivalentCells(nCell, 0, sys);
                    if (equiv && equiv.centeredCells) {
                        Object.values(equiv.centeredCells).forEach(cCell => {
                            if (symmetryOrder[cCell.system] > currentOrder) {
                                detectedHigherSyms.push({
                                    system: cCell.system,
                                    note: `${cCell.centering}-centered ${cCell.system}`,
                                    cell: cCell
                                });
                            }
                        });
                    }
                }
            });

            if (detectedHigherSyms.length > 0) {
                const uniqSyms = Array.from(new Map(detectedHigherSyms.map(item => [item.note, item])).values());
                
                if (yPos > 255) { doc.addPage(); yPos = 20; }
                
                doc.setFont(FONT.LABEL, 'bold').setFontSize(SIZE.BODY);
                doc.setTextColor(220, 38, 38); 
                doc.text("POSSIBLE HIGHER METRIC SYMMETRY", margin, yPos);
                doc.setTextColor(0, 0, 0); 
                yPos += 4.5;
                
                doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.SMALL);
                doc.text(`Heuristic comparison: absolute tolerance ${BRUTUS_LIMITS.symmetryTolerance} A for lengths and degrees for angles.`, margin + 2, yPos);
                yPos += 4;
                
                uniqSyms.forEach(sym => {
                    if (yPos > 275) { doc.addPage(); yPos = 20; }
                    const c = sym.cell;
                    let paramStr = `a=${c.a.toFixed(3)}, b=${c.b.toFixed(3)}, c=${c.c.toFixed(3)}`;
                    if (sym.system !== 'cubic' && sym.system !== 'orthorhombic' && sym.system !== 'tetragonal') {
                        paramStr += `, al=${c.alpha.toFixed(2)}, be=${c.beta.toFixed(2)}, ga=${c.gamma.toFixed(2)}`;
                    }
                    const labelStr = `* ${sym.note.toUpperCase()}:`;
                    doc.setFont(FONT.DATA, 'bold');
                    doc.text(labelStr, margin + 4, yPos);
                    doc.setFont(FONT.DATA, 'normal');
                    const labelW = doc.getTextWidth(labelStr);
                    const paramX = Math.max(margin + 50, margin + 4 + labelW + 3);
                    if (paramX + doc.getTextWidth(paramStr) > pdfWidth - margin) {
                        yPos += 3.5;
                        doc.text(paramStr, margin + 8, yPos);
                    } else {
                        doc.text(paramStr, paramX, yPos);
                    }
                    yPos += 4;
                });
                
                doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL);
                doc.text("Test and refine these possibilities before assigning a higher symmetry.", margin + 2, yPos);
                doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.TABLE_BODY);
                yPos += 4;
            }

        } catch (niggliError) {
            console.error("Niggli reduction failed:", niggliError);
            doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.BODY);
            doc.text('Reduction failed. See console for error.', margin + 5, yPos);
            yPos += 5;
        }

        yPos += 4;

        if (sol.analysis) {
             // The higher-symmetry list above can end near the foot of the
             // page; the heading was then left there alone, its text overleaf.
             if (yPos > 270) { doc.addPage(); yPos = 20; }
             doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.H2).text('Possible Extinctions:', margin, yPos);
             let extinctionList = sol.analysis.detectedExtinctions || [];
             let extinctionText = "";

             if (extinctionList.length > 0 && extinctionList[0] !== "None detected") {
                  // '; ' because a rule can itself contain ', ' (cubic F: "h+k, k+l, h+l=2n").
                  extinctionText = extinctionList.join('; ');
             } else {
                  extinctionText = "None clearly detected";
                  doc.setFont(FONT.DATA, 'italic'); 
             }

             const extinctionX = margin + 42;
             const extinctionMaxWidth = pdfWidth - extinctionX - margin; 
             const extinctionLines = doc.splitTextToSize(extinctionText, extinctionMaxWidth);

             doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY); 
             extinctionLines.forEach(line => {
                  if (yPos > 280) { 
                       doc.addPage();
                       yPos = 20;
                  }
                  doc.text(line, extinctionX, yPos);
                  yPos += 4; 
             });
             yPos += 3; 

             // --- SPACE-GROUP DETERMINATION -------------------------------
             // The determination is the Space Group MC's, not this report's.
             // It is reproduced verbatim from the fields the MC stamped onto
             // the solution when the user pressed "Add as solution"; the
             // report does not re-derive, re-order or second-guess it. When
             // no MC was run the report says so, rather than substituting
             // the weaker violation-tally ordering that used to sit here and
             // silently disagree with what was on screen.
             writeSgVerdict(sol);

             const sgCompatible = sol.analysis.compatibleSettings ||
                                  sol.analysis.rankedSpaceGroups || [];
             if (sgCompatible.length > 0) {
                 if (yPos > 260) { doc.addPage(); yPos = 20; }
                 doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.H2)
                    .text('Space groups compatible with the observed absences:', margin, yPos);
                 yPos += 6;

                 doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL);
                 const listNote = doc.splitTextToSize(
                     'Not a ranking. Settings are grouped by how many observed reflections contradict them ' +
                     'and listed by space-group number within each group. Ordering candidates by agreement ' +
                     'counts is unreliable, because a less-constrained setting can never score worse than a ' +
                     'more-constrained one it contains; use Solution > Test Space Group to compare hypotheses.',
                     pdfWidth - 2 * margin - 5);
                 listNote.forEach(l => {
                     if (yPos > 280) { doc.addPage(); yPos = 20; }
                     doc.text(l, margin + 5, yPos);
                     yPos += 3.5;
                 });
                 yPos += 1.5;
                 doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY);

                 if (sol.analysis.usedKa2SoftScoring) {
                     doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL);
                     const note = '(Hard = violations by real reflections. Soft = from Ka2-suspect/weak peaks only, shown for reference.)';
                     doc.text(note, margin + 5, yPos);
                     yPos += 4;
                     doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY);
                 }

                 const sgList = sgCompatible;
                 const groupsByViolation = {};
                 sgList.forEach(sg => {
                     const v = sg.hardViolations || 0;
                     if (!groupsByViolation[v]) groupsByViolation[v] = [];
                     groupsByViolation[v].push(sg);
                 });

                 const violationBuckets = Object.keys(groupsByViolation).map(Number).sort((a, b) => a - b);

                 const printViolationList = (list, header, italic) => {
                     if (!list || list.length === 0) return;
                     if (yPos > 280) { doc.addPage(); yPos = 20; }
                     doc.setFont(FONT.DATA, italic ? 'italic' : 'normal').setFontSize(SIZE.SMALL);
                     doc.text(header, margin + 10, yPos);
                     yPos += 3.5;
                     list.forEach(viol => {
                         if (yPos > 280) { doc.addPage(); yPos = 20; }
                         const violationLines = doc.splitTextToSize(`- ${viol}`, pdfWidth - margin - margin - 15);
                         violationLines.forEach(vl => {
                             if (yPos > 280) { doc.addPage(); yPos = 20; }
                             doc.text(vl, margin + 12, yPos);
                             yPos += 3.5;
                         });
                     });
                 };

                 violationBuckets.forEach(v => {
                     if (yPos > 270) { doc.addPage(); yPos = 20; }
                     doc.setFont(FONT.LABEL, 'bold').setFontSize(SIZE.BODY).text(`[${v} hard violation${v !== 1 ? 's' : ''}]:`, margin, yPos);
                     yPos += 5;

                     groupsByViolation[v].forEach(sg => {
                         if (yPos > 280) { doc.addPage(); yPos = 20; }

                         const softTag = sg.softViolations > 0 ? `  [+${sg.softViolations} soft]` : '';
                         const extTag = (sg.extinctionsTotal > 0)
                             ? `  [explains ${sg.extinctionsExplained}/${sg.extinctionsTotal} absences]` : '';
                         const acentricTag = (sg.centrosymmetric === false) ? '  [acentric]' : '';
                         doc.setFont(FONT.DATA, 'bold').setFontSize(SIZE.TABLE_BODY);
                         doc.text(`${sg.number}: ${sg.symbol}${softTag}${extTag}${acentricTag}`, margin + 5, yPos);
                         yPos += 4;

                         const unexplained = sg.extinctionsUnexplained || [];
                         if (unexplained.length > 0) {
                             if (yPos > 280) { doc.addPage(); yPos = 20; }
                             doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL);
                             doc.setTextColor(150, 60, 0);
                             // Wrapped: several conditions ran past the right edge.
                             doc.splitTextToSize(`Does not explain: ${unexplained.join('; ')}`, pdfWidth - 2 * margin - 10).forEach((l, i) => {
                                 if (i > 0) yPos += 3.5;
                                 doc.text(l, margin + 10, yPos);
                             });
                             doc.setTextColor(0, 0, 0);
                             yPos += 4;
                         }

                         const hardList = sg.violatedReflectionsHard || [];
                         const softList = sg.violatedReflectionsSoft || [];

                         printViolationList(hardList, 'Hard violations (reflections observed on lines this setting forbids):', false);
                         printViolationList(softList, 'Soft violations (Ka2-suspect/weak; shown for reference only):', true);

                         doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY);
                         yPos += 2;
                     });
                     yPos += 2;
                 });

                 // The list is capped. Say so explicitly: a truncated list
                 // read as complete is how "the correct group is not even a
                 // candidate" gets mistaken for "the correct group was ruled
                 // out".
                 const nTotal = sol.analysis.compatibleSettingsTotal;
                 if (Number.isFinite(nTotal) && nTotal > sgList.length) {
                     if (yPos > 280) { doc.addPage(); yPos = 20; }
                     doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL);
                     doc.text(`Showing ${sgList.length} of ${nTotal} compatible settings ` +
                              `(highest space-group numbers first within each violation group).`,
                              margin + 5, yPos);
                     doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY);
                     yPos += 4;
                 }
             }
             yPos += 3; 

             if (sol.analysis.centeringViolations && Object.keys(sol.analysis.centeringViolations).length > 0) {
                  if (yPos > 268) { doc.addPage(); yPos = 20; }
                  doc.setFont(FONT.LABEL, 'normal').setFontSize(SIZE.H2).text('Centering test violations:', margin, yPos); 
                  yPos += 5;
                  const ch = sol.analysis.centeringViolationsHard || {};
                  const cs = sol.analysis.centeringViolationsSoft || {};
                  const violText = Object.entries(sol.analysis.centeringViolations)
                      .sort(([,a], [,b]) => a - b)
                      .map(([key, val]) => {
                          const hardV = ch[key] != null ? ch[key] : val;
                          const softV = cs[key] != null ? cs[key] : 0;
                          return softV > 0 ? `${key}:${hardV}(+${softV} soft)` : `${key}:${hardV}`;
                      })
                      .join(', ');
                  doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY);
                  doc.splitTextToSize(violText, pdfWidth - 2 * margin).forEach((l, i) => {
                      if (i > 0) yPos += 4;
                      doc.text(l, margin, yPos);
                  });
                  yPos += 5;
                  if (sol.analysis.centeringViolations && sol.analysis.centeringViolationDetails) {
                       doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL); 
                       let detailsYOffset = 0; 

                       for (const type of ['I', 'F', 'A', 'B', 'C', 'R']) {   // R details were stored and never printed
                           const count = sol.analysis.centeringViolations[type];
                           const details = sol.analysis.centeringViolationDetails[type];

                           if ((count === 1 || count === 2) && details && details.length > 0) {
                               let detailText = `${type} violation${count > 1 ? 's' : ''}: `;
                               detailText += details.map(d =>
                                   `(${d.h},${d.k},${d.l}) at ${d.tth.toFixed(3)}°`
                               ).join('; ');

                               if (yPos + detailsYOffset > 285) { 
                                   doc.addPage();
                                   yPos = 20;
                                   detailsYOffset = 0; 
                               }
                               doc.text(detailText, margin + 5, yPos + detailsYOffset); 
                               detailsYOffset += 3.5; 
                           }
                       }
                       yPos += detailsYOffset; 
                       doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.BODY); 
                  }
                  yPos += 5;
             }
        } else {
            // No absence analysis at all (it can throw, and the MC's
            // "Add as solution" path tolerates that). The MC verdict is
            // stored on the solution itself and does not depend on the
            // analysis, so it must still be reported here.
            writeSgVerdict(sol);
        }
        yPos += 4; 
        if (yPos > 255) { doc.addPage(); yPos = 20; }

        doc.setFont(FONT.DATA, 'bold').setFontSize(SIZE.TABLE_HEADER);
        const tableHeader = ' h  k  l  | 2th_exp 2th_cor 2th_cal diff(2t)|   d_corr   d_calc  diff(d)';
        doc.text(tableHeader, margin, yPos); yPos += 4;
        
        const hklList = sol.analysis?.hklList || generateHKL_for_analysis(sol, lambda, tthMaxVal);
        if (hklList.length === 0) {
             doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.BODY).text('Could not generate theoretical reflections for this cell.', margin, yPos);
             yPos += 5;
             return; 
        }
    
        const ambiguousHkls = (sol.analysis ? sol.analysis.ambiguousHkls : new Set()) || new Set();
        const zeroCorr = sol.zero_correction || 0;
        const corrected_tth_obs = reportPeaks.map(p => ({
            ...p,
            tth_corr: p.tth - zeroCorr,
            // Where the cell fit placed the peak: a Ka1 line (p.lambda) at the
            // 2-theta its d-spacing has at lambda, every other peak at its own
            // (peakTthAtWavelength, js/crystallography/fit.js). Lines are
            // MATCHED in this frame and LISTED in the peak's own.
            tth_fit: peakTthAtWavelength(p, lambda) - zeroCorr
        }));
        // A calculated line in the frame of the peak it is listed against: at
        // lambda(Ka1) for a Ka1 line, so 2th_cal and diff(2t) compare like with
        // like (the d columns already used lambda(Ka1) for it).
        const lineFor = (hkl, peak) => {
            if (!hkl || !(peak.lambda > 0) || peak.lambda === lambda || !(hkl.d > 0)) return hkl;
            const s = peak.lambda / (2 * hkl.d);
            return (s < 1) ? { ...hkl, tth: 2 * Math.asin(s) * (180 / Math.PI) } : hkl;
        };
        const reportLines = [];
        const assignedHkls = new Set();

        corrected_tth_obs.forEach((corr_peak) => {
             let bestMatchHkl = null; let minDiff = Infinity;

             if (corr_peak.ka2Suspect && corr_peak.ka2ParentIdx != null && peaksAtStart[corr_peak.ka2ParentIdx]) {
                 const parentPeak = peaksAtStart[corr_peak.ka2ParentIdx];
                 // The parent is a Ka1 line: find its reflection where the fit put it.
                 const parentTthCorr = peakTthAtWavelength(parentPeak, lambda) - zeroCorr;
                 
                 let parentHkl = null; let minParentDiff = Infinity;
                 hklList.forEach(hkl => {
                     const diff = Math.abs(hkl.tth - parentTthCorr);
                     if (diff < minParentDiff) { minParentDiff = diff; parentHkl = hkl; }
                 });

                 if (parentHkl && lambdaKa2 && parentHkl.d > 0) {
                     const sinTheta2 = lambdaKa2 / (2 * parentHkl.d);
                     if (sinTheta2 < 1.0) {
                         const tthCalcKa2 = 2 * Math.asin(sinTheta2) * (180 / Math.PI);
                         bestMatchHkl = {
                             h: parentHkl.h, k: parentHkl.k, l: parentHkl.l,
                             tth: tthCalcKa2,
                             d: parentHkl.d
                         };
                         minDiff = Math.abs(bestMatchHkl.tth - corr_peak.tth_corr);
                     }
                 }
             } else {
                 hklList.forEach(hkl => { const diff = Math.abs(hkl.tth - corr_peak.tth_fit); if (diff < minDiff) { minDiff = diff; bestMatchHkl = hkl; } });
                 bestMatchHkl = lineFor(bestMatchHkl, corr_peak);
             }

             const indexWindow = tthError * 1.5;

             if (bestMatchHkl && minDiff < indexWindow && corr_peak.tth_corr >= tthMinVal && corr_peak.tth_corr <= tthMaxVal) {
                  reportLines.push({
                     h: bestMatchHkl.h, k: bestMatchHkl.k, l: bestMatchHkl.l,
                     tth_meas: corr_peak.tth, tth_corr: corr_peak.tth_corr,
                     tth_calc: bestMatchHkl.tth, d_calc: bestMatchHkl.d,
                     ka2Suspect: !!corr_peak.ka2Suspect,
                     hasKa2Child: !!corr_peak.hasKa2Child
                  });
                  assignedHkls.add(`${bestMatchHkl.h},${bestMatchHkl.k},${bestMatchHkl.l}`);
             }
        });
    
        hklList.forEach(hkl => {
             if (!assignedHkls.has(`${hkl.h},${hkl.k},${hkl.l}`) && hkl.tth >= tthMinVal && hkl.tth <= tthMaxVal) {
                  reportLines.push({ h: hkl.h, k: hkl.k, l: hkl.l, tth_meas: null, tth_corr: null, tth_calc: hkl.tth, d_calc: hkl.d });
             }
        });
        
        reportLines.sort((a, b) => a.tth_calc - b.tth_calc);
        
        doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.TABLE_BODY);
        
        reportLines.forEach(line => {
             if (yPos > 285) { doc.addPage(); yPos = 20; doc.setFont(FONT.DATA, 'bold').setFontSize(SIZE.TABLE_HEADER); doc.text(tableHeader, margin, yPos); yPos += 4; doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.TABLE_BODY); }
            
             const hkl_key = `${line.h},${line.k},${line.l}`;
             const isAmbiguous = ambiguousHkls.has(hkl_key);
             if (isAmbiguous) {
                 doc.setFont(FONT.DATA, 'italic');
             }

             let lambdaForD = lambda;
             if (line.hasKa2Child && lambdaKa1) lambdaForD = lambdaKa1;
             else if (line.ka2Suspect && lambdaKa2) lambdaForD = lambdaKa2;

             const d_corr = line.tth_corr ? lambdaForD / (2 * Math.sin(line.tth_corr * Math.PI / 360)) : null;

             const tth_m = line.tth_meas ? line.tth_meas.toFixed(3) : '-'; 
             const tth_c = line.tth_corr ? line.tth_corr.toFixed(3) : '-'; 
             const diff_2t = line.tth_corr ? (line.tth_corr - line.tth_calc).toFixed(3) : '-'; 

             const d_c_str = d_corr ? d_corr.toFixed(5) : '-'; 
             const diff_d = d_corr ? (d_corr - line.d_calc).toFixed(5) : '-';

             const _marker = line.hasKa2Child ? '*1' : (line.ka2Suspect ? '*2' : ''); 
             const hkl_nums = `${String(line.h).padStart(2)} ${String(line.k).padStart(2)} ${String(line.l).padStart(2)}`;
             const hkl_str = `${hkl_nums}${_marker}`.padEnd(10);
            
             let pdfLine = `${hkl_str}| ${tth_m.padStart(7)} ${tth_c.padStart(7)} ${line.tth_calc.toFixed(3).padStart(7)} ${diff_2t.padStart(8)}| ${d_c_str.padStart(8)} ${line.d_calc.toFixed(5).padStart(8)} ${diff_d.padStart(8)}`;
            
             if (isAmbiguous) {
                 pdfLine += ' *';
             }

             doc.text(pdfLine, margin, yPos);
            
             doc.setFont(FONT.DATA, 'normal'); 
             yPos += 3.5;
        });

        if (reportLines.some(l => l.hasKa2Child || l.ka2Suspect)) {
            if (yPos > 276) { doc.addPage(); yPos = 20; }
            doc.setFont(FONT.DATA, 'italic').setFontSize(SIZE.SMALL);
            const note1 = `(*1) Ka1 parent line: d_corr computed with Ka1 = ${lambdaKa1 ? lambdaKa1.toFixed(5) : '-'} A.`;
            const note2 = `(*2) Ka2 companion line: d_corr computed with Ka2 = ${lambdaKa2 ? lambdaKa2.toFixed(5) : '-'} A (same d-spacing as parent).`;
            if (reportLines.some(l => l.hasKa2Child)) { doc.text(note1, margin, yPos); yPos += 3.5; }
            if (reportLines.some(l => l.ka2Suspect)) { doc.text(note2, margin, yPos); yPos += 3.5; }
            doc.setFont(FONT.DATA, 'normal').setFontSize(SIZE.TABLE_BODY);
        }
    });

    const filename = `Indexing-Report-${now.getFullYear()}${String(now.getMonth() + 1).padStart(2, '0')}${String(now.getDate()).padStart(2, '0')}_${String(now.getHours()).padStart(2, '0')}${String(now.getMinutes()).padStart(2, '0')}.pdf`;
    const pages = doc.getNumberOfPages();
    if (pages > REPORT_PAGE_WARN && !await showNotice('Large report', `This report has ${pages} pages (more than ${REPORT_PAGE_WARN}). It may be slow to open and print. Save it anyway?`, { confirmLabel: 'Save', cancelLabel: 'Cancel' })) {
        showStatus('Report not saved.', 'info', 3000);
        return;
    }
    doc.save(filename);
    showStatus('PDF report generated and saved.', 'success');

} catch (error) {
    console.error("Failed to generate PDF:", error);
    showStatus("An error occurred during PDF generation.", 'error');
} finally {
    pdfReportBusy = false;
    // A report can be generated from the context menu WHILE a run is in
    // progress; the button is then the run's Stop button and must stay one
    // (setUIState owns it until the run ends).
    if (isIndexing) {
        ui.reportButton.textContent = 'Stop';
        ui.reportButton.disabled = false;
        document.body.style.cursor = 'wait';
    } else {
        ui.reportButton.textContent = 'Generate PDF Report';
        ui.reportButton.disabled = (solutions.length === 0);
        document.body.style.cursor = 'default';
    }
}
};
