// js/data/file-load.js
// Load File: reading, normalising and installing a pattern.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

// `Load File` is a <button> now rather than a <label for>, so the click has
// to be forwarded to the hidden input by hand. The trade is worth it: as a
// label it carried .file-input-label, whose background overrode
// .btn-secondary and made it a visibly different colour from `Save as`.
if (ui.fileInputLabel) ui.fileInputLabel.addEventListener('click', () => {
    if (!ui.fileInput) return;
    const open = () => ui.fileInput.click();
    if (typeof guardSessionLoss === 'function') guardSessionLoss('Loading a pattern', open);
    else open();
});
ui.fileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    // Re-arm the input at once: without this, choosing the SAME file again
    // (after fixing it, or after a failed load) fires no 'change' event.
    e.target.value = '';

    const MAX_FILE_SIZE_MB = BRUTUS_LIMITS.workspace.fileMaxMB;
    if (file.size > MAX_FILE_SIZE_MB * 1024 * 1024) {
        showStatus(`Error: File is too large (>${MAX_FILE_SIZE_MB} MB).`, "error");
        ui.fileInputLabel.classList.add('error');
        return;
    }
    // Taken after the size check: a file refused at once is not a read, and
    // must not cancel one still in progress.
    const loadToken = ++fileLoadToken;

    // Read, parse and validate BEFORE touching the session. The chip, the
    // file name and resetSessionState() used to come first, so a file that
    // failed to parse wiped the peaks and solutions and renamed the chip while
    // the previous pattern stayed plotted -- Save as then wrote the old data
    // under the new name. A failed load now leaves the current session alone.
    let text;
    // A .brml is a zip: the scan is read out of it (RawData0.xml) and parsed
    // as the XML it holds.
    let parseName = file.name;
    const containerNotes = [];
    try {
        if (/\.brml$/i.test(file.name)) {
            const brml = await extractBrmlRawData(await file.arrayBuffer());
            text = brml.text;
            parseName = brml.entryName;
            if (brml.scanCount > 1) containerNotes.push(`This .brml holds ${brml.scanCount} scans; the first (${brml.entryName}) was loaded.`);
        } else {
            text = await file.text();
            // UTF-16 read as UTF-8: its byte-order mark comes out as two
            // U+FFFD and every other character as NUL. Decode it properly.
            if (/^\uFFFD\uFFFD/.test(text) && text.includes('\u0000') && typeof file.arrayBuffer === 'function') {
                text = decodePatternBytes(await file.arrayBuffer());
            }
        }
    } catch (error) {
        if (loadToken !== fileLoadToken) return;
        showStatus(`Error reading file: ${error.message}`, "error");
        ui.fileInputLabel.classList.add('error');
        return;
    }
    // A newer selection or an unload supersedes this asynchronous read.
    if (loadToken !== fileLoadToken) return;
    // A run started while the file was being read works on the pattern that
    // was there: installing this one would abort it unasked (the "replace the
    // session?" question was put before the run existed). Project opening
    // already drops its load in this case.
    if (isIndexing) {
        showStatus(`${file.name} was not loaded: an indexing run started while it was being read. Load it again when the run ends.`, 'error');
        return;
    }
    // Nor while "Re-detect the peaks?" is open (a Strip Kα₂, preset or
    // wavelength change asked before replacing hand-edited peaks). The answer
    // is dropped once another pattern is in (confirmPeakRedetect), but the
    // control it was about already shows the new value: a file with no
    // wavelength of its own was installed with it -- stripped data under the
    // unstripped wavelength, or the reverse.
    if (typeof peakRedetectAsking !== 'undefined' && peakRedetectAsking) {
        showStatus(`${file.name} was not loaded: answer the open question first, then load it again.`, 'error');
        return;
    }
    let parsed;
    const _perfParseEnd = perfStart('parseFile');
    try {
        parsed = detectAndParseFile(parseName, text);
    } catch (error) {
        showStatus(`Error parsing file: ${error.message}`, "error");
        console.error(error);
        ui.fileInputLabel.classList.add('error');
        return;
    }
    _perfParseEnd(`(${parsed && parsed.tth ? parsed.tth.length : 0} points, ${file.name})`);

    ui.fileInputLabel.classList.remove('error');

    if (!parsed || !parsed.tth || parsed.tth.length === 0) {
        showStatus("Could not read data from file.", "error");
        ui.fileInputLabel.classList.add('error');
        return;
    }
    const notes = [...containerNotes, ...(Array.isArray(parsed.notes) ? parsed.notes : [])];


    // Clean some bad points
    let tth_in = parsed.tth;
    let int_in = parsed.intensity;
    
    if (tth_in.length !== int_in.length) {
        showStatus(`Error: Data file is corrupt. Mismatched column lengths.`, "error");
        ui.fileInputLabel.classList.add('error');
        return;
    }

    let tth_out = [];
    let int_out = [];
    let invalidCount = 0;
    let outOfRangeCount = 0;
    let negativeCount = 0;

    for (let i = 0; i < tth_in.length; i++) {
        const tth = tth_in[i];
        const intensity = int_in[i];

        // A non-numeric or infinite value is skipped and counted. Reading used
        // to STOP at the first one, so a single bad entry mid-scan silently cut
        // off everything after it.
        if (!Number.isFinite(tth) || !Number.isFinite(intensity)) { invalidCount++; continue; }

        // Points outside (0, 180) 2θ are not diffraction angles: a peak found
        // there has no physical d and makes a saved project unopenable.
        if (tth <= 0 || tth >= 180) { outOfRangeCount++; continue; }

        // 2θ to 6 decimals; intensity to 10 significant figures, not 6
        // decimals: data in small units (normalised, per monitor count) kept
        // one or two figures, and below 5e-7 became zero.
        tth_out.push(Number(tth.toFixed(6)));
        if (intensity < 0) negativeCount++;
        int_out.push(Number(Math.max(0, intensity).toPrecision(10))); // Clamp negative intensities to 0
    }

    // These go with the reader's notes, shown last: as status messages of
    // their own they were replaced at once by the wavelength message.
    if (invalidCount > 0) {
        notes.push(`${invalidCount} point${invalidCount === 1 ? '' : 's'} with a non-numeric (NaN/Inf) value ${invalidCount === 1 ? 'was' : 'were'} skipped.`);
    }
    if (outOfRangeCount > 0) {
        notes.push(`${outOfRangeCount} point${outOfRangeCount === 1 ? '' : 's'} outside 0–180° 2θ ${outOfRangeCount === 1 ? 'was' : 'were'} skipped.`);
    }

    if (tth_out.length === 0) {
         showStatus("Error: No valid data could be read from file.", "error");
        ui.fileInputLabel.classList.add('error');
        return;
    }
    if (negativeCount > 0) {
        notes.push(`${negativeCount} negative intensit${negativeCount === 1 ? 'y was' : 'ies were'} set to zero (a background-subtracted pattern?).`);
    }

    let descendingSteps = 0;
    for (let i = 1; i < tth_out.length; i++) if (tth_out[i] < tth_out[i - 1]) descendingSteps++;
    if (descendingSteps > 0) {
        console.warn("Unordered 2θ scan detected. Sorting ascending to prevent binary search failure...");
        // A scan recorded from high to low angle is simply reversed. Anything
        // else (several scans in one file, or a format read as two columns
        // that is not) is re-sorted too, but the user is told: sorted garbage
        // looks like a pattern.
        const fullyDescending = descendingSteps >= tth_out.length - 1;
        if (!fullyDescending) {
            notes.push(`${descendingSteps} of ${tth_out.length} points were out of 2θ order and were re-sorted: ` +
                       `several scans in one file, or a format this reader does not know?`);
        }
        const combined = tth_out.map((t, i) => ({ t, int: int_out[i] })).sort((a, b) => a.t - b.t);
        tth_out = combined.map(item => item.t);
        int_out = combined.map(item => item.int);
    }

    // Trim trailing zero-intensity points (detector parked past the end of
    // the scan). Done after the ascending sort so it always trims the
    // high-angle end, whatever the scan direction was.
    let lastNonZeroIndex = tth_out.length - 1;
    
    // Search backwards from the end
    while (lastNonZeroIndex >= 0) {
        // Exactly zero (negatives are already clamped to it): a fixed epsilon
        // would treat a whole pattern recorded in small units as empty.
        if (int_out[lastNonZeroIndex] > 0) {
            break; // Found the last real data point
        }
        lastNonZeroIndex--;
    }

    const trimmedCount = tth_out.length - (lastNonZeroIndex + 1);

    if (trimmedCount > 0) {
        // Trim the arrays by slicing
        tth_out = tth_out.slice(0, lastNonZeroIndex + 1);
        int_out = int_out.slice(0, lastNonZeroIndex + 1);
        notes.push(`${trimmedCount} trailing zero-intensity point${trimmedCount === 1 ? ' was' : 's were'} trimmed.`);
    }

    if (tth_out.length === 0) {
         showStatus("Error: No non-zero intensity data found.", "error");
         ui.fileInputLabel.classList.add('error');
         return;
    }
    // A pattern of one or two points cannot be searched for peaks; loading it
    // would still discard the current session for nothing.
    const minPoints = BRUTUS_LIMITS.parsers.minPatternPoints;
    if (tth_out.length < minPoints) {
        showStatus(`Error: only ${tth_out.length} valid point${tth_out.length === 1 ? '' : 's'} in ${file.name}; ` +
                   `at least ${minPoints} are needed. Nothing was replaced.`, 'error');
        ui.fileInputLabel.classList.add('error');
        return;
    }

    // The new pattern is good: only now does it replace the session.
    renderFileChip(file.name, file.size);
    loadedFileName = file.name;
    resetSessionState();

    // Radiation from the file, if it records one. Parsers return the raw
    // description (doublet lines, ratio, monochromator hint or a single
    // value); classifyFileWavelength maps it onto a preset or 'custom'.
    const fileRadiation = parsed.radiation ||
        (parsed.wavelength ? { single: parsed.wavelength } : null);
    const fileWl = fileRadiation ? classifyFileWavelength(fileRadiation) : { wavelength: null, presetMatch: null };
    loadedFileMeta = { size: file.size, radiation: fileRadiation };
    if (fileWl.note) notes.push(fileWl.note);
    if (fileWl.presetMatch) {
        ui.wavelengthPreset.value = fileWl.presetMatch;
        handleWavelengthPresetChange({ onLoad: true });
        showStatus(`Loaded preset wavelength from file: ${fileWl.presetMatch.replace('_', ' ')}`, 'info');
    } else if (fileWl.wavelength) {
        // A known wavelength that does not match a preset line.
        ui.wavelengthPreset.value = 'custom';
        ui.wavelength.value = fileWl.wavelength.toFixed(5);
        ui.stripKa2Checkbox.checked = false;
        ui.stripKa2Checkbox.disabled = true;
        showStatus(`Loaded custom wavelength from file: ${fileWl.wavelength.toFixed(5)} Å`, 'info');
    } else {
        // File has no wavelength: keep the radiation already set. Resetting
        // to Cu Kα here silently replaced a synchrotron λ between two files
        // of the same experiment and mis-scaled every d-spacing.
        showStatus(`No wavelength in file: keeping ${getWavelength().toFixed(5)} Å.`, 'info', 5000);
    }

    // Store full dataset
    fullExperimentalData = { tth: tth_out, intensity: int_out };
    updateWorkingData(); // This will apply stripping if needed

    // Data is now loaded: the file can be re-exported.
    if (ui.saveAsButton) ui.saveAsButton.disabled = false;


    // Hide placeholder, show chart, custom cursor (depuis sept 2025)
    ui.placeholder.style.display = 'none';
    ui.resultsContainer.style.display = 'flex';
    
    // Initialize chart if not already created
    if (!xrdChart) {
        initializeChart(); // Use the dedicated function
    } else {
        xrdChart.resetZoom('none'); // Reset zoom on new file
    }
    setExperimentalTrace(true);

    // Enable peak controls
    ui.peakControls.classList.remove('hidden');
    ui.indexingControls.classList.remove('hidden');

          
    setupTthSliders();
    findPeaks();
    if (typeof showWorkspaceView === 'function') showWorkspaceView('plot');
    if (typeof renderFileMeta === 'function') renderFileMeta();

    // A reader that loaded the file but had to leave part of it out (or
    // rescale it) says so. Last, because the status box holds one message and
    // the wavelength line above used to replace this one at once.
    if (notes.length) showStatus(notes.join(' '), 'info', 10000);
    
});
