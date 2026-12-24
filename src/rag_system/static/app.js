const $ = (id) => document.getElementById(id);
let key = '';

const element = (tag, text = '', className = '') => {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
};

// The key stays in memory, so closing the page signs you out.
const askForKey = () => new Promise((resolve) => {
  $('key').value = '';
  $('login').showModal();
  $('login').addEventListener('close', () => { key = $('key').value.trim(); resolve(); }, { once: true });
});

async function api(path, options = {}) {
  const headers = { ...options.headers, ...(key && { Authorization: `Bearer ${key}` }) };
  const response = await fetch(`/v1${path}`, { ...options, headers });
  if (response.status === 401) {
    await askForKey();
    if (key) return api(path, options);
  }
  const body = response.status === 204 ? null : await response.json();
  if (!response.ok) throw new Error(body.error.message);
  return body;
}

async function working(form, status, message, task) {
  const button = form.querySelector('button');
  button.disabled = true;
  status.className = '';
  status.textContent = message;
  try {
    status.textContent = (await task()) ?? '';
  } catch (error) {
    status.className = 'error';
    status.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

async function showSource(citation) {
  const { name, text } = await api(`/documents/${citation.document_id}/text`);
  // The server counts characters. JavaScript strings count some, such as emoji, twice.
  const characters = [...text];
  const slice = (from, to) => characters.slice(from, to).join('');
  const mark = element('mark', slice(citation.start, citation.end));
  $('source-name').textContent = name;
  $('source-text').replaceChildren(slice(0, citation.start), mark, slice(citation.end));
  mark.scrollIntoView({ block: 'center' });
}

function showAnswer(answer) {
  $('statements').replaceChildren(...answer.statements.map((statement) => {
    // Without a language model the statement is the quote, so show it once.
    const isQuote = statement.citations.some((citation) => citation.quote === statement.text);
    const item = element('li', isQuote ? '' : statement.text);
    for (const citation of statement.citations) {
      const quote = element('button', '', 'quote');
      quote.type = 'button';
      quote.append(element('mark', citation.quote), element('span', citation.document));
      quote.addEventListener('click', () => showSource(citation));
      item.append(quote);
    }
    return item;
  }));
  const removed = answer.removed_statements;
  $('removed').textContent = removed
    ? `${removed} ${removed === 1 ? 'statement was' : 'statements were'} left out because the quote or numbers didn't match.`
    : '';
  return answer.status === 'answered' ? '' : answer.answer;
}

async function listDocuments() {
  const documents = await api('/documents');
  $('documents').replaceChildren(...documents.map((entry) => {
    const item = element('li', entry.name);
    const remove = element('button', 'Delete');
    remove.setAttribute('aria-label', `Delete ${entry.name}`);
    remove.addEventListener('click', async () => {
      if (!confirm(`Delete ${entry.name}?`)) return;
      await api(`/documents/${entry.id}`, { method: 'DELETE' });
      await listDocuments();
    });
    item.append(remove);
    return item;
  }));
  if (!documents.length) $('documents').append(element('li', 'No documents yet. Add one to start asking questions.'));
}

$('ask').addEventListener('submit', (event) => {
  event.preventDefault();
  $('statements').replaceChildren();
  $('removed').textContent = '';
  const body = JSON.stringify({ question: $('question').value });
  working(event.target, $('status'), 'Searching and checking quotes…', async () =>
    showAnswer(await api('/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body })));
});

$('question').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    $('ask').requestSubmit();
  }
});

$('upload').addEventListener('submit', (event) => {
  event.preventDefault();
  const body = new FormData();
  body.append('file', $('file').files[0]);
  working(event.target, $('upload-status'), 'Adding the document…', async () => {
    const { document: added, added: isNew } = await api('/documents', { method: 'POST', body });
    event.target.reset();
    await listDocuments();
    return isNew ? `Added ${added.name}.` : `${added.name} was already here.`;
  });
});

const { model } = await (await fetch('/healthz')).json();
$('mode').textContent = model.startsWith('offline')
  ? 'Running without a language model. Answers are the closest matching lines, quoted as they are.'
  : 'Every quote is checked against the document before you see it.';
await listDocuments();
