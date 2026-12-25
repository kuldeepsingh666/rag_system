export const $ = (id) => document.getElementById(id);

export const element = (tag, text = '', className = '') => {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
};

export const button = (text, className, onClick) => {
  const node = element('button', text, className);
  node.type = 'button';
  node.addEventListener('click', onClick);
  return node;
};

// File names are often long and have no spaces, so this lets them break after an underscore.
export function showName(node, name) {
  node.replaceChildren(...name.split(/(?<=_)/).flatMap((part) => [part, element('wbr')]));
  return node;
}

// Other sites at the same address, as on GitHub Pages, share this storage. That's why names get a
// prefix. It can also be blocked, for example in private windows. Then nothing is remembered.
const PREFIX = 'rag_system.';
export const saved = (name) => { try { return JSON.parse(localStorage.getItem(PREFIX + name)); } catch { return null; } };
export const save = (name, value) => { try { localStorage.setItem(PREFIX + name, JSON.stringify(value)); } catch { /* fine */ } };
