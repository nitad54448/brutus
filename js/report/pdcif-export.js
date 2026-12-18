// js/report/pdcif-export.js
// pdCIF export of a solution.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

// 4. Action: Export pdCIF
document.getElementById('ctx-pdcif').addEventListener('click', () => {
    const target = ctxTargetSolution();
    if (target) {
        generatePdCIF(target);
    }
});
const generatePdCIF = (sol) => {
    // Fetch original wavelength based on preset to match the raw data export
    let wl = getWavelength();
    let isDoublet = false;
    let wlKa1, wlKa2, wlRatio;
    
    const presetVal = ui.wavelengthPreset.value;
    if (presetVal !== 'custom') {
        const [element, type] = presetVal.split('_');
        const data = WAVELENGTH_PRESETS[element];
        if (data) {
            if (type === 'avg') {
                isDoublet = true;
                wlKa1 = data.ka1;
                wlKa2 = data.ka2;
                wlRatio = data.ratio;
            } else {
                wl = data.ka1;
            }
        }
    }
    
    // Brutus: 2th_corr = 2th_obs - Z. pdCIF: 2th_calc = 2th_meas + offset.
    const pdCifOffset = -(sol.zero_correction || 0);

    let cif = `data_brutus_solution\n\n`;
    cif += `_audit_creation_method 'Brutus'\n`;
    // Refined parameters carry their standard deviation in the CIF notation,
    // 7.49701(28), as the report prints them; a parameter fixed by the symmetry
    // is written plainly (an axis tied to a carries a's).
    const sig = (sol.errors && typeof sol.errors === 'object') ? sol.errors : {};
    const withSu = (value, su, places) => (typeof formatWithError === 'function' && Number.isFinite(su) && su > 0)
        ? formatWithError(value, su) : value.toFixed(places);
    const tiedToA = ['cubic', 'tetragonal', 'hexagonal'].includes(sol.system);
    cif += `_cell_length_a       ${withSu(sol.a, sig.s_a, 5)}\n`;
    cif += `_cell_length_b       ${withSu(sol.b || sol.a, Number.isFinite(sig.s_b) ? sig.s_b : (tiedToA ? sig.s_a : NaN), 5)}\n`;
    cif += `_cell_length_c       ${withSu(sol.c || sol.a, Number.isFinite(sig.s_c) ? sig.s_c : (sol.system === 'cubic' ? sig.s_a : NaN), 5)}\n`;
    // Same defaults as everywhere else: a hexagonal cell that carries no
    // gamma is 120, not 90.
    cif += `_cell_angle_alpha    ${withSu(sol.alpha ?? 90, sig.s_alpha, 3)}\n`;
    cif += `_cell_angle_beta     ${withSu(sol.beta ?? 90, sig.s_beta, 3)}\n`;
    cif += `_cell_angle_gamma    ${withSu(sol.gamma ?? (sol.system === 'hexagonal' ? 120 : 90), sig.s_gamma, 3)}\n`;
    // The volume carries its s.u. too (s_V, propagated from the cell's).
    cif += `_cell_volume         ${withSu(sol.volume, sig.s_V, 3)}\n\n`;
    
    // --- Space group -------------------------------------------------
    //
    // The symmetry tags are written ONLY when a Space Group MC run actually
    // produced a determination. sgClass and sgMembers are attached by the
    // "Add cell refined under ..." handler and by nothing else, so a plain
    // indexed solution has neither and exports with '?' -- which is what
    // CIF means by "not determined". Asserting a space group nobody
    // established would be worse than leaving it blank: the reader has no
    // way to tell a guess from a result.
    //
    // Two further rules, both about not overclaiming:
    //   * _space_group_name_H-M_alt means a real Hermann-Mauguin symbol. An
    //     extinction-class label (P--c, I4(1)--) is not one -- it names a
    //     set of groups powder data cannot separate -- so a class-only
    //     result also gets '?', with the class recorded in a comment.
    //   * Values are quoted and forced to ASCII. CIF 1.1 is an ASCII
    //     format and the class labels carry subscript digits, which is
    //     enough on its own for some parsers to reject the file.
    const toAsciiSg = (t) => String(t == null ? '' : t)
        .replace(/[\u2080-\u2089]/g, d => String(d.charCodeAt(0) - 0x2080))
        .replace(/[\u2212\u2013\u2014]/g, '-')
        // Merged class labels join their members with an identity sign.
        .replace(/\u2261/g, '=')
        // Labels can come from a project file; a line break would end the
        // '#' comment and let the rest be read as CIF data.
        .replace(/[\r\n]+/g, ' ')
        // Whatever else is not printable ASCII: the file must stay ASCII.
        .replace(/[^\x20-\x7e]/g, '?');
    // A CIF value in the quotes it does not contain. Apostrophes used to be
    // deleted to make single quotes safe, which would change any symbol
    // that carries one (Hall's 2' axis); with both kinds, a text field.
    const cifQuote = (v) => !v.includes("'") ? `'${v}'` : !v.includes('"') ? `"${v}"` : `\n;${v}\n;`;

    // The group simulated on the plot (the one the user last chose) is the one written; the others go in the notes.
    const chosenAll = solutionSGs(sol);
    const chosenSg = chosenAll.find(g => g.symbol && g.setting_id && g.setting_id === sol.simSG) || chosenAll.slice().reverse().find(g => g.symbol) || null;
    const mcRan = !!(chosenSg || sol.sgClass || (sol.sgMembers && sol.sgMembers.length));
    const decisiveNats = BRUTUS_LIMITS.absences.decisiveNats;

    let sgName = null;          // a definite H-M symbol, or null
    let sgNumber = null;
    const notes = [];
    // Test Space Group's verdict on this cell, written whichever way the symbol
    // was chosen: the closing status line says "the file records that", so the
    // file has to. null: Test Space Group ran but no other surviving class was
    // refined to the same depth, so there is no margin -- not decisive, and
    // said so. Infinity (the only class the data do not contradict) needs no note.
    //
    // `aboutSymbol`: whether the verdict is about the symbol written. A group
    // chosen afterwards in Explore can belong to another extinction class
    // altogether; the verdict is then about the class the scan picked, and
    // neither the file nor the status may hand it to the chosen group.
    let notDecisiveNoted = false;
    const pushMarginNote = (aboutSymbol) => {
        const noMargin = sol.sgMargin === null && !!sol.sgClass;
        if (!((typeof sol.sgMargin === 'number' && sol.sgMargin !== Infinity) || noMargin)) return;
        if (!noMargin && sol.sgMargin >= decisiveNats) {
            notes.push(`Margin over the runner-up: ${sol.sgMargin.toFixed(1)} nats (decisive).`);
        } else {
            notes.push(`NOT DECISIVE: ${sgMarginSummary(sol.sgMargin).text} ` +
                       `(${decisiveNats.toFixed(1)} needed).` + (aboutSymbol ? ' Treat the symbol as one of several.' : ''));
            if (aboutSymbol) notDecisiveNoted = true;
        }
    };
    // The written group is the one Test Space Group added this cell under:
    // the same setting, or (projects that predate the setting id) the same
    // Hall symbol.
    const chosenIsTested = !!chosenSg && (
        (!!chosenSg.setting_id && chosenSg.setting_id === sol.sgSettingId) ||
        (!!chosenSg.hall && chosenSg.hall === sol.sgHall));

    if (!mcRan) {
        notes.push('No space group analysis was run for this cell, so the symmetry');
        notes.push('is left undetermined. The cell parameters above are complete and');
        notes.push('usable on their own; assume P 1 unless you know otherwise.');
    } else if (chosenSg) {
        // Chosen by the user (Explore Space Group, Convert): a definite symbol.
        sgName = toAsciiSg(chosenSg.symbol).trim() || null;
        if (Number.isFinite(chosenSg.number)) sgNumber = chosenSg.number;
        notes.push(`Space group chosen by the user: ${toAsciiSg(chosenSg.label)}` +
                   (chosenSg.source ? ` (${toAsciiSg(chosenSg.source)}).` : '.'));
        const others = chosenAll.filter(g => g !== chosenSg);
        if (others.length) notes.push(`Also held for this solution: ${others.map(g => toAsciiSg(g.label)).join('; ')}.`);
        if (sol.sgClass) {
            if (chosenIsTested) {
                notes.push(`Test Space Group: extinction class ${toAsciiSg(sol.sgClass)}.`);
            } else {
                notes.push(`Test Space Group added this cell under extinction class ${toAsciiSg(sol.sgClass)}` +
                           (sol.sgMembers && sol.sgMembers.length ? ` (${toAsciiSg(sol.sgMembers[0])})` : '') + '.');
                notes.push('The group above was chosen separately; the verdict below is about that class, not about it.');
            }
        }
        pushMarginNote(chosenIsTested);
    } else {
        if (sol.sgMembers && sol.sgMembers.length > 0) {
            const parts = String(sol.sgMembers[0]).split(' (');
            sgName = toAsciiSg(parts[0]).trim() || null;
            if (parts.length > 1) {
                const n = parseInt(parts[1].replace(')', ''), 10);
                if (Number.isFinite(n) && n >= 1 && n <= 230) sgNumber = n;
            }
        }
        if (sol.sgClass) {
            notes.push(`Test Space Group: extinction class ${toAsciiSg(sol.sgClass)}` +
                       (sol.sgMembers && sol.sgMembers.length > 1
                           ? `, ${sol.sgMembers.length} groups share these absences: ` +
                             sol.sgMembers.map(toAsciiSg).join(', ')
                           : ''));
        }
        pushMarginNote(true);
        if (!sgName) {
            notes.push('Only an extinction class was determined, not a single space');
            notes.push('group, so the symmetry tags are left undetermined.');
        }
    }

    // The Hall symbol, when there is one. This is the tag that names a
    // SETTING rather than a group: IT number 62 covers Pnma, Pmnb, Pbnm,
    // Pcmn, Pmcn and Pnam, and they forbid different reflections in the
    // same cell. Without it a reader has to infer the setting from the H-M
    // string, which fails on whitespace and on symbols that collide across
    // settings. powder5 reads this tag in preference to the H-M string for
    // exactly that reason.
    const sgHall = toAsciiSg(chosenSg ? chosenSg.hall : sol.sgHall).trim() || null;

    for (const line of notes) cif += `# ${line}\n`;
    cif += `_space_group_name_H-M_alt       ${sgName ? cifQuote(sgName) : '?'}\n`;
    cif += `_space_group_IT_number          ${sgNumber != null ? sgNumber : '?'}\n`;
    if (sgHall) cif += `_space_group_name_Hall          ${cifQuote(sgHall)}\n`;
    cif += `\n`;

    cif += `_pd_calib_2theta_offset         ${pdCifOffset.toFixed(5)}\n\n`;

    if (isDoublet) {
        cif += `loop_\n`;
        cif += `    _diffrn_radiation_wavelength_id\n`;
        cif += `    _diffrn_radiation_wavelength\n`;
        cif += `    _diffrn_radiation_wavelength_wt\n`;
        cif += `  1  ${wlKa1.toFixed(6)}  1.0\n`;
        cif += `  2  ${wlKa2.toFixed(6)}  ${wlRatio.toFixed(5)}\n\n`;
    } else {
        cif += `_diffrn_radiation_wavelength    ${wl.toFixed(6)}\n\n`;
    }
    
    cif += `_diffrn_radiation_probe         x-ray\n\n`;

    cif += `loop_\n`;
    cif += `_pd_meas_2theta_scan\n`;
    cif += `_pd_meas_intensity_total\n`;
    
    // Write raw data (limited to the indexing range)
    const tMin = parseFloat(ui.tthMinSlider.value);
    const tMax = parseFloat(ui.tthMaxSlider.value);
    const tth = fullExperimentalData.tth;
    const int = fullExperimentalData.intensity;
    for (let i = 0; i < tth.length; i++) {
        if (tth[i] >= tMin && tth[i] <= tMax) {
            // Six decimals, as the loader keeps and the other exports write:
            // five moved a 0.0131303-degree grid off its steps.
            cif += `${tth[i].toFixed(6)} ${int[i]}\n`;
        }
    }

    // Trigger download
    const blob = new Blob([cif], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${baseNameNoExt(loadedFileName) || 'pattern'}_sol.CIF`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(() => URL.revokeObjectURL(url), 1000);

    // Say what the file carries. A pdCIF with no symmetry is perfectly
    // valid -- the cell is complete -- but some refinement programs build
    // their lattice inputs FROM the space group, so an absent one can leave
    // them nowhere to put the cell. Better heard here than puzzled over
    // somewhere else.
    if (!mcRan) {
        showStatus("pdCIF exported with no space group: none was determined for this cell. " +
                   "Run Solution > Test Space Group first if you need one. The cell is complete — if the " +
                   "receiving program requires a space group, start from P 1.", 'info', 9000);
    } else if (!sgName) {
        showStatus(`pdCIF exported with no space group: only the extinction class ` +
                   `${toAsciiSg(sol.sgClass)} was resolved, which is not a single space group. ` +
                   `The cell is complete; the candidate groups are listed in a comment.`,
                   'info', 9000);
    } else if (notDecisiveNoted) {
        showStatus(`pdCIF exported with space group ${sgName}, but Test Space Group was ` +
                   `NOT decisive (${sgMarginSummary(sol.sgMargin).text}). The file ` +
                   `records that; treat the symbol as one of several.`, 'info', 9000);
    }
};
