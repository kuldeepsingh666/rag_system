import { request, start } from './connection.js';

const $ = (id) => document.getElementById(id);

const element = (tag, text = '', className = '') => {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
};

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
  const { name, text } = await request(`/documents/${citation.document_id}/text`);
  // Python counts characters. JavaScript strings count some, such as emoji, twice.
  const characters = [...text];
  const slice = (from, to) => characters.slice(from, to).join('');
  const mark = element('mark', slice(citation.start, citation.end));
  $('source-name').textContent = name;
  $('source-text').replaceChildren(slice(0, citation.start), mark, slice(citation.end));
  mark.scrollIntoView({ block: 'center' });
}

// Without an AI model, nothing has judged whether the quotes answer the question.
const QUOTES_ONLY = {
  answered: 'These lines match your question most closely, but may not answer it. Use an AI model to get a written answer.',
  insufficient_evidence: 'Nothing in the documents matches this closely enough. Try other words, or use an AI model.',
};

function showAnswer(answer) {
  $('statements').replaceChildren(...answer.statements.map((statement) => {
    // Without a language model the statement is the quote, so show it once.
    const isQuote = statement.citations.some((citation) => citation.quote === statement.text);
    const item = element('li');
    if (!isQuote) item.append(element('p', statement.text));
    for (const citation of statement.citations) {
      const quote = element('button', '', 'quote');
      quote.type = 'button';
      quote.append(element('mark', citation.quote), element('span', citation.document));
      quote.addEventListener('click', () => showSource(citation));
      item.append(quote);
    }
    return item;
  }));

  const { input_tokens: input, output_tokens: output } = answer.usage;
  const facts = [];
  if (input + output) {
    const name = $('model').querySelector(`option[value="${CSS.escape(answer.model)}"]`)?.textContent;
    facts.push(`${name ?? answer.model} took ${answer.seconds} seconds and ${(input + output).toLocaleString()} tokens.`);
  }
  const removed = answer.removed_statements;
  if (removed) facts.push(`${removed} ${removed === 1 ? 'statement was' : 'statements were'} left out because the quote or numbers didn't match.`);
  $('about').textContent = facts.join(' ');
  if (answer.model === 'offline/quoting') return QUOTES_ONLY[answer.status];
  return answer.status === 'answered' ? '' : answer.answer;
}

async function listModels() {
  const models = await request('/models');
  $('model').replaceChildren(...[...new Set(models.map((model) => model.provider))].map((provider) => {
    const group = document.createElement('optgroup');
    group.label = provider;
    const members = models.filter((model) => model.provider === provider);
    group.append(...members.map((model) => new Option(model.name, model.id)));
    return group;
  }));
  const saved = remembered();
  if (models.some((model) => model.id === saved)) $('model').value = saved;
}

// Storage can be blocked, for example in private windows. Then the choice isn't remembered.
const remembered = () => { try { return localStorage.getItem('model'); } catch { return null; } };
const remember = (id) => { try { localStorage.setItem('model', id); } catch { /* fine */ } };

async function listDocuments() {
  const documents = await request('/documents');
  $('documents').replaceChildren(...documents.map((entry) => {
    const item = element('li', entry.name);
    const remove = element('button', 'Delete');
    remove.setAttribute('aria-label', `Delete ${entry.name}`);
    remove.addEventListener('click', async () => {
      if (!confirm(`Delete ${entry.name}?`)) return;
      await request(`/documents/${entry.id}`, { method: 'DELETE' });
      await listDocuments();
    });
    item.append(remove);
    return item;
  }));
  if (!documents.length) $('documents').append(element('li', 'No documents yet. Add one to start asking questions.'));
}

$('model').addEventListener('change', () => remember($('model').value));

$('ask').addEventListener('submit', (event) => {
  event.preventDefault();
  $('statements').replaceChildren();
  $('about').textContent = '';
  working(event.target, $('status'), 'Searching and checking quotes…', async () => {
    await ready;
    const body = { question: $('question').value, model: $('model').value };
    return showAnswer(await request('/ask', { method: 'POST', body }));
  });
});

$('question').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    $('ask').requestSubmit();
  }
});

$('upload').addEventListener('submit', (event) => {
  event.preventDefault();
  working(event.target, $('upload-status'), 'Adding the document…', async () => {
    const { document: entry, added } = await request('/documents', { method: 'POST', body: $('file').files[0] });
    event.target.reset();
    await listDocuments();
    return added ? `Added ${entry.name}.` : `${entry.name} was already here.`;
  });
});

const ready = (async () => {
  const { examples } = await start((message) => { $('status').textContent = message; });
  $('examples').replaceChildren(...examples.map((text) => {
    const button = element('button', text, 'plain');
    button.type = 'button';
    button.addEventListener('click', () => {
      $('question').value = text;
      $('ask').requestSubmit();
    });
    return button;
  }));
  await listModels();
  await listDocuments();
})();
ready.catch((error) => {
  $('status').className = 'error';
  $('status').textContent = error.message;
});
