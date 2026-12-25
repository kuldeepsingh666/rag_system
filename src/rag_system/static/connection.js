// How the page reaches the app: over HTTP, to the server that sent the page.
// The browser demo replaces this file with demo/connection.js, which has the same exports.
import { askForKey } from './dialog.js';

// The key stays in memory, so closing the page signs you out.
let key = '';

export const examples = [];
export const start = async () => {};

export async function request(path, { method = 'GET', body } = {}) {
  const headers = key ? { Authorization: `Bearer ${key}` } : {};
  let content;
  if (body instanceof File) {
    content = new FormData();
    content.append('file', body);
  } else if (body) {
    content = JSON.stringify(body);
    headers['Content-Type'] = 'application/json';
  }
  const response = await fetch(`v1${path}`, { method, headers, body: content });
  if (response.status === 401) {
    key = await askForKey('API key', 'This server only answers people who have a key.');
    if (!key) throw new Error('This server needs an API key.');
    return request(path, { method, body });
  }
  const result = response.status === 204 ? null : await response.json();
  if (!response.ok) throw new Error(result.error.message);
  return result;
}
