// Runs before the page is drawn, so a saved choice doesn't flash the other colors first.
try {
  document.documentElement.dataset.theme = JSON.parse(localStorage.getItem('rag_system.theme')) ?? '';
} catch { /* Storage can be blocked. Then the device's own setting applies. */ }
