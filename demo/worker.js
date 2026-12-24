// Runs the app's Python code in the browser, on its own thread so the page stays responsive.

const at = (path) => new URL(path, import.meta.url).href;
const get = async (path) => {
  const response = await fetch(at(path));
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response;
};
const quietly = { messageCallback() {} };

async function start() {
  const { loadPyodide } = await import('./pyodide/pyodide.mjs');
  const [python, files, app, documents] = await Promise.all([
    loadPyodide({ indexURL: at('pyodide/') }),
    get('files.json').then((response) => response.json()),
    get('app.zip').then((response) => response.arrayBuffer()),
    get('documents.json').then((response) => response.json()),
  ]);
  await python.loadPackage(files.wheels.map((name) => at(`wheels/${name}`)), quietly);
  python.unpackArchive(app, 'zip');
  const bridge = python.pyimport('bridge');
  bridge.add_samples(JSON.stringify(documents));

  // Few visitors add a PDF, so the code that reads them loads when it's first needed.
  let pdfReader;
  const readPdfs = () => (pdfReader ??= python.loadPackage(at(`wheels/${files.pdfWheel}`), quietly));
  return { bridge, readPdfs };
}

async function answer({ method, path, body, key }) {
  const { bridge, readPdfs } = await ready;
  if (key) return bridge.set_key(key.provider, key.value);
  if (body?.name?.toLowerCase().endsWith('.pdf')) await readPdfs();
  return JSON.parse(bridge.handle(method, path, body));
}

// Listen before anything has loaded, because messages that arrive earlier would be lost.
self.onmessage = async ({ data: { id, ...request } }) => {
  try {
    self.postMessage({ id, reply: await answer(request) });
  } catch (error) {
    console.error(error);
    self.postMessage({ id, reply: { error: 'Something went wrong in the demo. Reload the page to try again.' } });
  }
};
const ready = start();
