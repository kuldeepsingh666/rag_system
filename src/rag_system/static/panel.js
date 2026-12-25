// The panel beside the answers: where a quote comes from, and the list of documents.
import { request } from './connection.js';
import { $, button, element, showName } from './dom.js';

let documents = new Map();
const texts = new Map(); // documents opened so far, as lists of characters
let latest = 0;
let openId = null;
let openQuote = null;

// On small screens the panel is a drawer that covers the page.
export const isDrawer = () => getComputedStyle($('panel')).position === 'fixed';

export function openPanel(tab) {
  for (const name of ['source', 'documents']) {
    $(name).hidden = name !== tab;
    $(`${name}-tab`).setAttribute('aria-pressed', name === tab);
  }
  if (isDrawer() && !$('panel').matches(':popover-open')) $('panel').showPopover();
}

const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;
const which = (pages) => (pages.length > 5 ? `${pages.length} pages` : `Page${pages.length > 1 ? 's' : ''} ${pages.join(', ')}`);

function aboutPages({ scanned_pages: scanned, unread_pages: unread }) {
  const notes = [];
  if (scanned.length) notes.push(`${which(scanned)} ${scanned.length > 1 ? 'were' : 'was'} read with text recognition, so check important numbers in the original.`);
  if (unread.length) notes.push(`${which(unread)} couldn't be read.`);
  return notes.join(' ');
}

function closeSource(note) {
  openId = openQuote = null;
  $('source-name').textContent = 'No source open';
  $('source-note').textContent = note;
  $('copy').hidden = true;
  $('source-text').replaceChildren();
}

// Opens a whole document, with the quote marked if one was chosen.
export async function openSource(id, quote) {
  openPanel('source'); // First, because hidden text can't be scrolled to the quote.
  const ticket = ++latest;
  try {
    if (!texts.has(id)) texts.set(id, [...(await request(`/documents/${id}/text`)).text]);
  } catch (error) {
    closeSource(error.message); // Someone may have deleted the document.
    return;
  }
  if (ticket !== latest) return; // Something else was chosen while this was loading.
  // Python counts characters. JavaScript strings count some, such as emoji, twice.
  const slice = (from, to) => texts.get(id).slice(from, to).join('');
  const { start, end } = quote ?? { start: 0, end: 0 };
  const mark = element('mark', slice(start, end));
  openId = id;
  openQuote = quote;
  showName($('source-name'), documents.get(id).name);
  $('source-note').textContent = aboutPages(documents.get(id));
  $('copy').hidden = !quote;
  $('source-text').replaceChildren(...(quote ? [slice(0, start), mark, slice(end)] : [slice(0)]));
  if (quote) mark.scrollIntoView({ block: 'center' });
  else $('source-text').scrollTop = 0;
}

export async function listDocuments() {
  const list = await request('/documents');
  documents = new Map(list.map((entry) => [entry.id, entry]));
  $('library').textContent = plural(list.length, 'document');
  $('documents-tab').textContent = `Documents ${list.length}`;
  $('document-list').replaceChildren(...list.map((entry) => {
    const item = element('li');
    const remove = button('Delete', 'link', async () => {
      if (!confirm(`Delete ${entry.name}?`)) return;
      await request(`/documents/${entry.id}`, { method: 'DELETE' });
      texts.delete(entry.id);
      if (openId === entry.id) closeSource('Its document was deleted.');
      await listDocuments();
    });
    remove.setAttribute('aria-label', `Delete ${entry.name}`);
    item.append(showName(button('', 'name', () => openSource(entry.id)), entry.name), remove);
    if (aboutPages(entry)) item.append(element('p', aboutPages(entry)));
    return item;
  }));
  return list.length;
}

async function add(file, report) {
  report(`Adding ${file.name}…`);
  const { document: entry, added } = await request('/documents', { method: 'POST', body: file, report });
  texts.delete(entry.id); // A second try can read more of the same file.
  await listDocuments();
  if (!isDrawer()) await openSource(entry.id);
  return added ? `Added ${entry.name}. ${aboutPages(entry)}` : `${entry.name} was already here.`;
}

async function addAll(files) {
  const status = $('upload-status');
  const report = (message) => { status.textContent = message; };
  const results = [];
  status.className = '';
  for (const file of files) {
    try {
      results.push(await add(file, report));
    } catch (error) {
      status.className = 'error';
      results.push(`${file.name}: ${error.message}`);
    }
  }
  report(results.join('\n'));
}

// Files are added one after another, also when more are chosen in the meantime.
let queue = Promise.resolve();
export function addFiles(files) {
  const chosen = [...files]; // The browser empties its own list as soon as the event is over.
  queue = queue.then(() => addAll(chosen));
  return queue;
}

for (const name of ['source', 'documents']) $(`${name}-tab`).addEventListener('click', () => openPanel(name));
$('library').addEventListener('click', () => openPanel('documents'));
for (const id of ['add', 'add-here']) $(id).addEventListener('click', () => $('file').click());
$('file').addEventListener('change', () => {
  addFiles($('file').files);
  $('file').value = ''; // so that the same file can be chosen again
});
addEventListener('dragover', (event) => event.preventDefault());
addEventListener('drop', (event) => {
  event.preventDefault();
  addFiles(event.dataTransfer.files);
});
$('copy').addEventListener('click', async () => {
  await navigator.clipboard.writeText(`${openQuote.quote}\n(${openQuote.document})`);
  $('copy').textContent = 'Copied';
  setTimeout(() => { $('copy').textContent = 'Copy quote'; }, 2000);
});
