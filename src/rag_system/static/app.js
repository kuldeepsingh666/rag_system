import { describeAnswer, showAnswer } from './answer.js';
import { examples, request, start } from './connection.js';
import { $, button, element, save, saved } from './dom.js';
import { addFiles, listDocuments } from './panel.js';

const LONGEST_LIST = 20;
const SEARCHING = 'Searching and checking quotes…';
const hasKeyboard = matchMedia('(pointer: fine)');

async function ask(question) {
  const turn = element('article', '', 'turn');
  const status = element('p', $('status').textContent || SEARCHING); // The app may still be starting.
  status.setAttribute('role', 'status');
  turn.append(element('h2', question), status);
  $('start').hidden = true;
  if (!$('upload-status').textContent.endsWith('…')) $('upload-status').textContent = '';
  $('turns').append(turn);
  turn.scrollIntoView();
  if ($('menu').matches(':popover-open')) $('menu').hidePopover();
  if (!hasKeyboard.matches) $('question').blur(); // The on-screen keyboard would cover the answer.
  try {
    await ready;
    status.textContent = SEARCHING;
    const model = $('model').value;
    const answer = await request('/ask', { method: 'POST', body: { question, model } });
    const name = $('model').querySelector(`option[value="${CSS.escape(answer.model)}"]`)?.textContent;
    status.textContent = describeAnswer(answer);
    turn.append(...showAnswer(answer, question, name ?? answer.model));
    remember(question);
  } catch (error) {
    status.className = 'error';
    status.textContent = error.message;
    if (!$('question').value) $('question').value = question;
  }
}

function remember(question) {
  const others = (saved('questions') ?? []).filter((other) => other !== question);
  save('questions', [question, ...others].slice(0, LONGEST_LIST));
  listQuestions();
}

function listQuestions() {
  const questions = saved('questions') ?? [];
  $('asked').hidden = !questions.length;
  $('questions').replaceChildren(...questions.map((question) => {
    const item = element('li');
    item.append(button(question, 'link', () => ask(question)));
    return item;
  }));
}

async function tryExample({ file, question }) {
  if (file) {
    const data = await (await fetch(file)).blob();
    await addFiles([new File([data], file.split('/').pop())]);
  }
  await ask(question);
}

function listExamples() {
  $('examples').replaceChildren(...examples.map((example) => {
    const item = element('li');
    const choice = button(example.label ?? example.question, 'plain', async () => {
      choice.disabled = true;
      await tryExample(example).finally(() => { choice.disabled = false; });
    });
    item.append(choice);
    return item;
  }));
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
  if (models.some((model) => model.id === saved('model'))) $('model').value = saved('model');
}

const isDark = () => (document.documentElement.dataset.theme
  || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light')) === 'dark';
const nameTheme = () => { $('theme').textContent = isDark() ? 'Light mode' : 'Dark mode'; };

function fitQuestion() {
  $('question').style.height = 'auto';
  $('question').style.height = `${$('question').scrollHeight}px`;
}

$('ask').addEventListener('submit', (event) => {
  event.preventDefault();
  const question = $('question').value.trim();
  $('question').value = '';
  fitQuestion();
  if (question) ask(question);
});
$('question').addEventListener('input', fitQuestion);
$('question').addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  $('ask').requestSubmit();
});
$('model').addEventListener('change', () => save('model', $('model').value));
$('new').addEventListener('click', () => {
  $('turns').replaceChildren();
  $('start').hidden = false;
  if ($('menu').matches(':popover-open')) $('menu').hidePopover();
  if (hasKeyboard.matches) $('question').focus();
});
$('forget').addEventListener('click', () => { save('questions', []); listQuestions(); });
$('theme').addEventListener('click', () => {
  document.documentElement.dataset.theme = isDark() ? 'light' : 'dark';
  save('theme', document.documentElement.dataset.theme);
  nameTheme();
});

nameTheme();
listExamples();
listQuestions();
const ready = (async () => {
  await start((message) => { $('status').textContent = message; });
  await listModels();
  if (!await listDocuments()) $('status').textContent = 'Add a document to start.';
})();
ready.catch((error) => {
  $('status').className = 'error';
  $('status').textContent = error.message;
});
