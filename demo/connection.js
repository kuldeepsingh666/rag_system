// How the page reaches the app in the browser demo: a worker on this page instead of a server.
import { askForKey } from './dialog.js';

const FREE_TIER = ' Google has a free tier, and may use what you send on it to improve its products.';

export const examples = [
  { question: 'Which firm led the Series B round?' },
  { question: 'Who said "The natural language query feature is game-changing"?' },
  { question: 'What was TechVenture’s Q4 2025 revenue?' },
  {
    label: 'Read a scanned invoice, and find out when it’s due',
    file: new URL('../demo/scanned_invoice.pdf', import.meta.url).href,
    question: 'When is payment due for invoice INV-20877?',
  },
];

// A worker started from a blob follows this page's security policy, which lets it contact
// only this site and the three model providers. A worker started from a file wouldn't.
const script = `import ${JSON.stringify(new URL('../demo/worker.js', import.meta.url).href)};`;
const url = URL.createObjectURL(new Blob([script], { type: 'text/javascript' }));
const worker = new Worker(url, { type: 'module' });

const waiting = new Map();
let next = 0;
const send = (message, transfer = []) => new Promise((resolve, reject) => {
  waiting.set(next, { resolve, reject });
  worker.postMessage({ id: next++, ...message }, transfer);
});
worker.onmessage = ({ data }) => { waiting.get(data.id).resolve(data.reply); waiting.delete(data.id); };
worker.onerror = () => {
  for (const { reject } of waiting.values()) reject(new Error('Python couldn’t start in this browser. Try a recent version of Chrome, Edge, Firefox or Safari.'));
  waiting.clear();
};

export async function start(report) {
  report('Starting Python in your browser. The first visit downloads about 9 MB…');
  await request('/models');
  report('');
}

export async function request(path, { method = 'GET', body, report } = {}) {
  const content = body instanceof File
    ? { name: body.name, data: new Uint8Array(await body.arrayBuffer()) }
    : body;
  const { result, error } = await send({ method, path, body: content });
  if (error) throw new Error(error);

  if (result?.pages_to_read) {
    const { readPages } = await import('../demo/scans.js');
    const read = await readPages(content.data, result.pages_to_read, (message) => report(`${content.name}: ${message}`));
    return request(path, { method, body: { ...content, read } });
  }
  if (!result?.needs_key) return result;

  const { needs_key: provider, label, refused } = result;
  const note = `Your key stays in this tab and is sent only to ${label}, along with your question and the passages it needs.`
    + (provider === 'google' ? FREE_TIER : '');
  const value = await askForKey(refused ? `${refused} Try another one.` : `Your ${label} API key`, note);
  if (!value) throw new Error(`Using this model needs your own ${label} API key. The quotes-only option needs none.`);
  await send({ key: { provider, value } });
  return request(path, { method, body });
}
