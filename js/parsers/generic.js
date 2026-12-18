// js/parsers/generic.js
// Generic two/three-column text reader (.xy, .dat, .csv, .txt ...).
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

    /**
     * Generic 2-column parser. This is the fallback for most text files.
     * Includes validation logic for 2-theta (X) and step size (dX).
     */
    const parseDataFile = (text, fileName = "") => {
        const limits = BRUTUS_LIMITS.parsers;
        // Quoted CSV ("10.0","1234"): the quotes go. A quoted field holding one
        // comma between digits ("10,5";"1234,5") is one number with a decimal
        // comma -- a separator cannot sit inside a field -- and gets a dot.
        const unquote = (line) => line.indexOf('"') < 0 ? line
            : line.replace(/"([^"]*)"/g, (_, field) => /^\s*[+-]?\d+,\d+\s*$/.test(field) ? field.replace(',', '.') : field)
                  .replace(/"/g, '');
        const lines = text.trim().split(/\r?\n/).map(unquote);
        const tth = [], intensity = [];
        let last_x = -Infinity;
        let suspicious_steps = 0;
        let positive_x_values = 0;
        let negative_steps = 0;
        let headerLines = 0;
        let dataStarted = false;
        // Many two-column exports note the wavelength in a header line
        // ("Wavelength 0.79764", "# lambda = 1.5406"). Without it the file
        // silently loaded as Cu Kα, which mis-scales every d-spacing.
        let headerWavelength = null;
        // The unit may sit before the value, "Lambda(A) 1.5406", or after it,
        // "wavelength = 0.15406 nm" (or "nanometers"); nm is converted, anything
        // else is angstroms. A decimal comma ("1,5406") is read too: skipped,
        // the file silently kept the previous radiation.
        //
        // The value must be set off from the keyword: by its unit in brackets,
        // or by ':', '=', ',' or ';', or by a space. A comma is a decimal mark
        // only with digits on both sides. Without both rules a comma used as
        // a separator was read as one: "Wavelength,2.2897" gave 0.2 Å and
        // "Lambda1,2 = 1.54056, 1.54439" 1.2 Å, both inside the plausible
        // range, so every d-spacing came out wrong. The unit may be written in
        // brackets of either kind; U+FFFD is an "Å" written in Latin-1 and
        // decoded as UTF-8, U+212B the Angstrom sign.
        const WAVELENGTH_RX = /(?:wave\s*-?\s*length|lambda|\u03bb)(?:\s*[(\[]\s*(nm|a|\u00e5|\u212b|\ufffd|ang\w*)\s*[)\]]\s*[:=,;]?\s*|\s*[:=,;]\s*|\s+)([0-9]+,[0-9]+|[0-9]*\.[0-9]+)\s*(nm\b|nanomet\w*)?/i;
        let headerWavelengthNm = false;
        const noteWavelength = (line) => {
            if (headerWavelength !== null) return;
            const m = WAVELENGTH_RX.exec(line);
            const inNm = !!m && /^n/i.test(m[1] || m[3] || '');
            const v = m ? parseFloat(m[2].replace(',', '.')) * (inNm ? 10 : 1) : NaN;
            if (v > limits.minHeaderWavelength && v < limits.maxHeaderWavelength) { headerWavelength = v; headerWavelengthNm = inNm; }
        };

        // Per-line decimal-comma test (see below). A row whose angle happens
        // to be whole ("11\t1234,5") cannot be told from CSV on its own, so
        // the verdict of the unambiguous rows is applied to the whole file.
        const lineHasDecimalComma = (rawLine) => !rawLine.includes('.') && /,/.test(rawLine) &&
            (rawLine.includes(';') || /\d,\d+\s+[+-]?\d/.test(rawLine));
        // Data rows only: a header such as "Sample: quartz, run 3; operator AB"
        // passes the test above, and its verdict turned every dot-free CSV row
        // into a single number, so those rows were dropped without a word.
        const hasLetters = (line) => /[a-zA-Z]/.test(line.replace(/([0-9.])[eE][+-]?(?=\d)/g, '$1'));
        const fileUsesDecimalComma = lines.some(line => {
            const t = line.trim();
            return !/^(?:#|\/\/|!|;)/.test(t) && !hasLetters(t) && lineHasDecimalComma(t);
        });

        lines.forEach(line => {
            // Skip commented or empty lines
            if (line.startsWith('#') || line.startsWith('//') || line.startsWith('!') || line.startsWith(';') || line.trim() === '') {
                if (!dataStarted) { headerLines++; noteWavelength(line); }
                return;
            }
            
            // Skip non-commented header lines (that contain letters). An
            // exponent marker is not a letter here: a file written as
            // "1.000e+01 2.345e+03" (numpy.savetxt's default format) is all
            // data, and testing the raw line rejected every row of it.
            if (!dataStarted) {
                if (hasLetters(line)) {
                    headerLines++;
                    noteWavelength(line);
                    return;
                }
            }

            // Decimal comma vs comma separator.
            // "10,5 200" (European decimal) and "10.5,200.7" or "10, 200" (CSV)
            // are all valid and cannot be told apart by a blanket substitution,
            // so decide per line. A comma is a DECIMAL MARK when there is no dot
            // anywhere AND either a semicolon separates the columns or a digit-comma-digit
            // token is separated from the next column by whitespace. Otherwise
            // the comma is the field separator.
            const rawLine = line.trim();
            const commaCount = (rawLine.match(/,/g) || []).length;
            const hasDot = rawLine.includes('.');
            const commaIsDecimal = commaCount > 0 && !hasDot &&
                (fileUsesDecimalComma || lineHasDecimalComma(rawLine));
            const sanitizedLine = commaIsDecimal
                ? rawLine.replace(/,(\d)/g, '.$1')
                : rawLine.replace(/,/g, ' ');
            const parts = sanitizedLine.split(/[\s;]+/);
            if (parts.length < 2) return;

            const x = parseFloat(parts[0]);
            const y = parseFloat(parts[1]);

            // If we get non-numeric data, it's either a header or a bad line.
            // Infinity counts as non-numeric: "Infinity" (or an overflowing
            // 1e999) used to pass, and the loader then cut the scan at it.
            // Until the data start, both fields must be whole numbers: a
            // letter-free header such as "15.01.2024 10:30" read through
            // parseFloat became the point (15.01, 10).
            if (!Number.isFinite(x) || !Number.isFinite(y) ||
                (!dataStarted && !(Number.isFinite(Number(parts[0])) && Number.isFinite(Number(parts[1]))))) {
                if (!dataStarted) headerLines++; // Still in the header
                return;
            }
            
            dataStarted = true; // First valid numeric pair found

            // vérif
            if (x > 0) positive_x_values++;

            if (last_x !== -Infinity) {
                const dX = x - last_x;
                if (dX < 0) {
                    negative_steps++; // Data is descending
                } else if (dX > 0 && (dX < limits.minTypicalStepDeg || dX > limits.maxTypicalStepDeg)) {
                    suspicious_steps++; // Step size is weird
                }
            }
            last_x = x;
            

            tth.push(x);
            intensity.push(y);
        });

        // Final checks. The two that mean "this may not be a two-column pattern"
        // are returned as notes, which the loader shows; the console alone
        // reaches nobody.
        const notes = [];
        if (tth.length > limits.genericWarningMinPoints) {
            if (positive_x_values / tth.length < limits.positiveFraction) {
                const msg = 'Most 2θ (first column) values are zero or negative, which is unusual for a diffraction pattern: check the file format.';
                console.warn(`Data File (${fileName}) Warning: ${msg}`);
                notes.push(msg);
            }
            if (negative_steps / tth.length > limits.descendingFraction) {
                 console.warn(`Data File (${fileName}) Warning: Data appears to be sorted in descending 2-theta order.`);
            }
            if (suspicious_steps / tth.length > limits.suspiciousFraction) {
                const msg = `Many points have a 2θ step outside the usual ${limits.minTypicalStepDeg}°–${limits.maxTypicalStepDeg}°: check that the file is a two-column pattern.`;
                console.warn(`Data File (${fileName}) Warning: ${msg}`);
                notes.push(msg);
            }
        } else if (tth.length === 0) {
             throw new Error(`Could not parse any 2-column data from ${fileName}. File may be binary or have an unknown header.`);
        }

        // A unitless header value that is no tube line in angstroms but is one
        // read as nm ("Wavelength 0.15406") is used as written -- synchrotron
        // wavelengths of 0.1-0.2 A are real -- but the user is told.
        if (headerWavelength !== null && !headerWavelengthNm && typeof nearestPresetLine === 'function' &&
            !nearestPresetLine(headerWavelength) && nearestPresetLine(headerWavelength * 10)) {
            notes.push(`The header gives a wavelength of ${headerWavelength} with no unit; it was read as ${headerWavelength} Å. ` +
                       `If it is in nm, set ${(headerWavelength * 10).toFixed(5)} Å.`);
        }

        const out = { tth, intensity };
        if (headerWavelength !== null) out.radiation = { single: headerWavelength };
        if (notes.length) out.notes = notes;
        return out;
    };
