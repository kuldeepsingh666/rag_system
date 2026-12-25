// Draws an answer. Words from documents look different from words that the app or a model wrote.
import { element, showName } from './dom.js';
import { isDrawer, openSource } from './panel.js';

export const QUOTES_ONLY = 'offline/quoting';
const COMMON = new Set(('a an and any are as at be by can could did do does for from had has have how i if in is it its '
  + 'long many me much my of often on or our should tell that the their there they this to was we were what when where '
  + 'which who whose why will with would you your').split(' '));
const WORD = /[\p{L}\p{N}]+/gu;
const stem = (word) => word.toLowerCase().replace(/(?<=..[^s])s$/, '').slice(0, 5);

// Marks the question's words, as search engines do. "Founded" also marks "founder".
function markWords(text, question) {
  const wanted = new Set((question.match(WORD) ?? []).filter((word) => !COMMON.has(word.toLowerCase())).map(stem));
  const parts = [];
  let end = 0;
  for (const { 0: word, index } of text.matchAll(WORD)) {
    if (!wanted.has(stem(word))) continue;
    const between = text.slice(end, index);
    if (parts.length && between === ' ') parts.at(-1).append(` ${word}`);
    else parts.push(between, element('mark', word));
    end = index + word.length;
  }
  return [...parts, text.slice(end)];
}

function choose(card, citation) {
  document.querySelector('.quote[aria-current]')?.removeAttribute('aria-current');
  card.setAttribute('aria-current', 'true');
  openSource(citation.document_id, citation);
}

function quoteCard(citation, words) {
  const card = element('li', '', 'quote');
  const quote = element('blockquote');
  const source = showName(element('button'), citation.document);
  source.type = 'button';
  quote.append(...words);
  card.append(quote, source);
  // The whole card works, so it's easy to hit. The button is for keyboards and screen readers.
  card.addEventListener('click', () => {
    if (getSelection().isCollapsed) choose(card, citation); // Otherwise, someone is copying text.
  });
  return card;
}

export function showAnswer(answer, question, modelName) {
  const list = element('ol', '', 'answer');
  const quotesOnly = answer.model === QUOTES_ONLY;
  for (const { text, citations } of answer.statements) {
    if (quotesOnly) {
      list.append(quoteCard(citations[0], markWords(text, question)));
      continue;
    }
    const quotes = element('ul');
    quotes.append(...citations.map((citation) => quoteCard(citation, [element('mark', citation.quote)])));
    const statement = element('li');
    statement.append(element('p', text), quotes);
    list.append(statement);
  }
  const first = list.querySelector('.quote');
  if (first && !isDrawer()) choose(first, answer.statements[0].citations[0]);

  const facts = [];
  const tokens = answer.usage.input_tokens + answer.usage.output_tokens;
  if (tokens) facts.push(`${modelName} took ${answer.seconds} seconds and ${tokens.toLocaleString()} tokens.`);
  const removed = answer.removed_statements;
  if (removed) facts.push(`${removed} ${removed === 1 ? 'statement was' : 'statements were'} left out because the quote or numbers didn't match.`);
  return facts.length ? [list, element('p', facts.join(' '), 'facts')] : [list];
}

// Without an AI model, nothing has judged whether the quotes answer the question.
export function describeAnswer({ model, status, answer }) {
  if (model !== QUOTES_ONLY) return status === 'answered' ? '' : answer;
  return status === 'answered'
    ? 'Closest matches, which may not answer it. Choose an AI model for a written answer.'
    : 'Nothing in the documents matches this closely enough. Try other words, or choose an AI model.';
}
