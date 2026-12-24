const $ = (id) => document.getElementById(id);

// Resolves to the key, or to '' if the person cancels.
export const askForKey = (label, note) => new Promise((resolve) => {
  $('key').value = '';
  $('key-label').textContent = label;
  $('key-note').textContent = note;
  $('key-dialog').returnValue = '';
  $('key-dialog').showModal();
  $('key-dialog').addEventListener('close', () => {
    const key = $('key-dialog').returnValue === 'ok' ? $('key').value.trim() : '';
    $('key').value = '';
    resolve(key);
  }, { once: true });
});
