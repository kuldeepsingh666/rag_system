// Reads scanned pages on the visitor's own device. PDF.js draws a page, and Tesseract finds its
// words. The server uses Docling for this, but in a browser that would be a 120 MB download.
import * as pdfjs from './scans/pdf.min.mjs';
import Tesseract from './scans/tesseract.esm.min.js';

const at = (path) => new URL(`scans/${path}`, import.meta.url).href;
pdfjs.GlobalWorkerOptions.workerSrc = at('pdf.worker.min.mjs');

const DOTS_PER_INCH = 250;
const MAX_PIXELS = 8_000_000; // An A4 page has 6 million.
const MAX_PAGES = 50;
// How sure Tesseract has to be of a page, out of 100. On pages made worse step by step, it still
// got 90% of the words right at 82, but only 58% at 57.
const MIN_CONFIDENCE = 75;
const BY_COLUMN = '3'; // Tesseract's numbers for finding the columns and paragraphs itself,
const STRAIGHT_ACROSS = '4'; // and for reading the whole width of the page.

// Returns the text of each page by its number, without the ones that can't be read well.
export async function readPages(data, numbers, report) {
  if (numbers.length > MAX_PAGES) {
    throw new Error(`It has ${numbers.length} scanned pages, and the demo reads up to ${MAX_PAGES}.`);
  }
  report('Getting ready to read a scan. The first time downloads about 5 MB…');
  const reader = await Tesseract.createWorker('eng', 1, {
    workerPath: at('worker.min.js'), corePath: at(''), langPath: at('.').slice(0, -1), cacheMethod: 'none',
  });
  try {
    // The default way of telling ink from paper fails where a photo of a page has a shadow.
    await reader.setParameters({ thresholding_method: '2', user_defined_dpi: String(DOTS_PER_INCH) });
    const pdf = await pdfjs.getDocument({ data: data.slice(), wasmUrl: at('wasm/') }).promise;
    const found = {};
    for (const [index, number] of numbers.entries()) {
      report(`Reading page ${index + 1} of ${numbers.length}…`);
      const text = await readPage(reader, await pdf.getPage(number));
      if (text) found[number] = text;
    }
    return found;
  } finally {
    await reader.terminate(); // It holds a lot of memory.
  }
}

async function readPage(reader, page) {
  for (const turn of [0, 90, 270, 180]) { // Pages are often scanned sideways.
    const canvas = await draw(page, turn);
    const { text, confidence, blocks } = await recognize(reader, canvas, BY_COLUMN);
    if (!text.trim()) return '';
    if (confidence < MIN_CONFIDENCE) continue;
    return hasLooseColumns(blocks) ? (await recognize(reader, canvas, STRAIGHT_ACROSS)).text : text;
  }
  return '';
}

async function recognize(reader, canvas, layout) {
  await reader.setParameters({ tessedit_pageseg_mode: layout });
  return (await reader.recognize(canvas, { rotateAuto: true }, { text: true, blocks: true })).data;
}

async function draw(page, turn) {
  const { width, height } = page.getViewport({ scale: 1 });
  const scale = Math.min(DOTS_PER_INCH / 72, Math.sqrt(MAX_PIXELS / (width * height)));
  const viewport = page.getViewport({ scale, rotation: page.rotate + turn });
  const canvas = document.createElement('canvas');
  canvas.width = viewport.width;
  canvas.height = viewport.height;
  await page.render({ canvas, viewport }).promise;
  return canvas;
}

// In a table without ruled lines, each column can be taken for a text of its own, and then the
// amounts lose their rows. The sign is short lines side by side, all at the same heights.
function hasLooseColumns(blocks) {
  const columns = blocks.map(({ bbox, paragraphs }) => {
    const lines = paragraphs.flatMap((paragraph) => paragraph.lines);
    const words = lines.reduce((total, line) => total + line.words.length, 0) / lines.length;
    return { ...bbox, lines: lines.map((line) => line.bbox), words };
  });
  const level = (a, b) => Math.abs(a.y0 + a.y1 - b.y0 - b.y1) / 2 < (a.y1 - a.y0) / 3;
  const inRows = (a, b) => a.lines.filter((line) => b.lines.some((other) => level(line, other))).length >= 0.9 * a.lines.length;
  return columns.some((a) => a.lines.length >= 3 && a.words <= 2 && columns.some((b) => (
    b.words <= 5 && (a.x1 <= b.x0 || b.x1 <= a.x0) && inRows(a, b))));
}
