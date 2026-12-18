// js/parsers/detect.js
// Picks the reader for a file from its content and extension.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

    // Text of a data file from its bytes. Blob.text() decodes UTF-8 only, so a
    // UTF-16 file (Excel's "Unicode text", some Windows exports) arrived as
    // NUL-separated characters and was refused as "binary". Its byte-order
    // mark says which UTF-16 it is; anything else is UTF-8 (whose own mark
    // TextDecoder drops).
    const decodePatternBytes = (buffer) => {
        const bytes = new Uint8Array(buffer);
        const encoding = bytes[0] === 0xFF && bytes[1] === 0xFE ? 'utf-16le'
            : bytes[0] === 0xFE && bytes[1] === 0xFF ? 'utf-16be' : 'utf-8';
        return new TextDecoder(encoding).decode(bytes);
    };

    const detectAndParseFile = (fileName, rawContent) => {
        // One line-ending convention for every reader. A CR-only file (old Mac,
        // some instrument exports) is otherwise a single "line" and loads as a
        // one-point pattern with no error.
        const fileContent = String(rawContent).replace(/\r\n?/g, '\n');
        const name = fileName.toLowerCase();
        const lines = fileContent.trim().split(/\r?\n/);
        const firstLine = lines.length > 0 ? lines[0].trim() : '';
        const upperContent = fileContent.substring(0, BRUTUS_LIMITS.parsers.formatSniffChars).toUpperCase();

        // Parser Registry
        const PARSER_REGISTRY = [
            { // XRDML
                test: (name, content) => name.endsWith('.xrdml') || (content.includes('<?xml') && content.includes('<xrdMeasurement')),
                parser: parseXrdmlFile
            },
            { // Bruker DIFFRAC XML: <RawData> (RawData0.xml from a .brml, or a .brml
              // already extracted by file-load.js). '<RawData ' / '<RawData>' does not
              // match the <RawDataView> elements of other formats.
                test: (name, content) => /<RawData[\s>]/.test(content.substring(0, 4000)),
                parser: parseBrukerXmlFile
            },
            { // UXD
                // _FILEVERSION need not be the first line: converted files open with ';' comments.
                test: (name, content, firstLine) => name.endsWith('.uxd') || firstLine.startsWith('_FILEVERSION') ||
                    /^\s*_FILEVERSION\s*=/m.test(content.substring(0, BRUTUS_LIMITS.parsers.formatSniffChars)),
                parser: parseUxdFile
            },
            { // Rigaku RAS
                test: (name, content, firstLine, upper) => name.endsWith('.ras') || upper.includes('*RAS_HEADER_START'),
                parser: parseRigakuRasFile
            },
            { // Philips UDF (text). The .rd and .sd files of the same instruments are
              // BINARY: they used to be handed to the UDF reader and came back as
              // "No [Data] section found", which names neither the format nor the way out.
                test: (name) => name.endsWith('.rd') || name.endsWith('.sd'),
                parser: () => { throw new Error('Philips .rd and .sd files are binary and are not read. Export the scan as .udf, .xrdml or two-column text.'); }
            },
            {
                test: (name) => name.endsWith('.udf'),
                parser: parsePhilipsUdfFile
            },
            { // GSAS raw data: STD / ESD / FXY / FXYE (the BANK line says which)
                // A real BANK line carries numbers ("BANK 1 4000 800 CONST ...");
                // a ".xy" header such as "Bank: sample 3" must not claim the file.
                test: (name, content, firstLine, upper, allLines) => allLines.some(line => /^BANK\s+\d+\s+\d+/i.test(line.trim())),
                parser: (content) => parseGsasFile(content)
            },
            { // FullProf free format (start/step/end + N values per line)
                test: (name, content, firstLine, upper, allLines) => scanFullProfDat(allLines) !== null,
                parser: parseFullProfDatFile
            },
            { // Jade MDI (treat as 2-column)
                 test: (name, content, firstLine, upper) => name.endsWith('.mdi') && (upper.includes('2-THETA, INTENSITY') || upper.startsWith('(SAMPLE')),
                 parser: (content) => parseDataFile(content, fileName)
            },
            { // pdCIF
                test: (name, content) => name.endsWith('.cif') || content.includes('_pd_meas_2theta_scan'),
                parser: parsePdCifFile
            }
        ];
        
        // A matching reader owns the file. An unsupported or damaged known
        // format must not be reinterpreted as generic angle/intensity data.
        for (const rule of PARSER_REGISTRY) {
            if (rule.test(name, fileContent, firstLine, upperContent, lines))
                return rule.parser(fileContent, fileName);
        }

        // Fallback for all other 2-column-like formats (.xy, .csv, .txt, .dat, .asc, etc.)
        return parseDataFile(fileContent, fileName);
    };
