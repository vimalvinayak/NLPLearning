// Frontend logic: classify emails, show the shelves, send user feedback to the API.
const SHELVES = ["inbox", "review", "quarantine"];

const SAMPLES = {
  spam: "Congratulations! You have won a free iPhone. Click here to claim your prize now.",
  ham: "Hi team, the sprint review is moved to Thursday 3 PM. Please update your Jira tickets before the meeting.",
  phishing: "Your account has been suspended. Verify your password immediately at this link.",
};

const VERDICTS = {
  inbox: { icon: "📥", title: "Delivered to inbox" },
  review: { icon: "🟡", title: "Needs review" },
  quarantine: { icon: "🚫", title: "Quarantined" },
};

const emailBox = document.getElementById("email-text");
const classifyBtn = document.getElementById("classify-btn");
const resultBox = document.getElementById("result");
const themeBtn = document.getElementById("theme-btn");

// ---------- helpers ----------
async function api(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  if (!response.ok) {
    throw new Error(`Server error ${response.status}`);
  }
  return response.json();
}

// Build an element with TEXT only (textContent never runs HTML -> XSS-safe)
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function percent(probability) {
  return probability === null ? "n/a" : `${Math.round(probability * 100)}%`;
}

// ---------- tabs ----------
function showTab(name) {
  document.querySelectorAll(".tab").forEach((tab) => tab.classList.toggle("active", tab.dataset.tab === name));
  document.querySelectorAll(".panel").forEach((panel) => (panel.hidden = panel.id !== name));
  if (SHELVES.includes(name)) loadShelf(name);
  if (name === "overview") loadStats();
}

// ---------- classifier ----------
async function classify() {
  const text = emailBox.value.trim();
  if (!text) {
    showError("Please paste an email first.");
    return;
  }
  classifyBtn.disabled = true;
  classifyBtn.textContent = "Classifying...";
  try {
    const email = await api("/emails", { method: "POST", body: JSON.stringify({ text }) });
    renderResult(email);
    loadStats();
  } catch (error) {
    showError(`Could not classify: ${error.message}`);
  } finally {
    classifyBtn.disabled = false;
    classifyBtn.textContent = "Classify";
  }
}

function showError(message) {
  resultBox.replaceChildren(el("p", "error", message));
  resultBox.hidden = false;
}

function renderResult(email) {
  const verdict = VERDICTS[email.action];
  const head = el("div", `verdict ${email.action}`);
  head.append(el("span", "verdict-icon", verdict.icon), el("h2", "", verdict.title));

  const meter = el("div", "meter");
  const fill = el("div", `meter-fill ${email.action}`);
  fill.style.width = email.spam_probability === null ? "0%" : percent(email.spam_probability);
  meter.append(fill);

  const summary = el("p", "muted", `Spam probability: ${percent(email.spam_probability)} · saved as email #${email.id}`);
  resultBox.replaceChildren(head, meter, summary);

  if (email.reason) resultBox.append(el("p", "reason", `⚠ ${email.reason}`));
  if (email.action !== "inbox" && email.spam_words.length) {
    const words = el("div", "words");
    words.append(el("span", "muted", "Why spam:"));
    email.spam_words.forEach((word) => words.append(el("span", "word", word)));
    resultBox.append(words);
  }
  resultBox.hidden = false;
}

// ---------- shelves (inbox / review / quarantine) ----------
async function loadShelf(shelf) {
  const list = document.getElementById(`list-${shelf}`);
  try {
    const emails = await api(`/emails?status=${shelf}`);
    const cards = emails.map((email) => emailCard(email, shelf));
    list.replaceChildren(...(cards.length ? cards : [el("p", "empty", "Nothing here yet.")]));
  } catch (error) {
    list.replaceChildren(el("p", "error", `Could not load: ${error.message}`));
  }
}

function emailCard(email, shelf) {
  const card = el("article", "card email");
  const meta = el("div", "meta");
  meta.append(
    el("span", `badge ${email.action}`, `Model: ${email.action}`),
    el("span", "muted", `Spam ${percent(email.spam_probability)}`),
    el("span", "muted", `#${email.id} · ${email.created_at} UTC`),
  );
  card.append(meta, el("p", "email-text", email.text));
  if (email.reason) card.append(el("p", "reason", `⚠ ${email.reason}`));
  if (email.user_label) card.append(el("p", "corrected", `✔ You marked this as ${email.user_label}`));

  const buttons = el("div", "actions");
  if (shelf !== "inbox") buttons.append(actionButton("Release", "release", email.id, shelf));
  if (shelf !== "quarantine") buttons.append(actionButton("Report spam", "report-spam", email.id, shelf));
  card.append(buttons);
  return card;
}

function actionButton(label, action, emailId, shelf) {
  const button = el("button", action === "release" ? "btn ghost" : "btn danger", label);
  button.addEventListener("click", async () => {
    button.disabled = true;
    try {
      await api(`/emails/${emailId}/${action}`, { method: "POST" });
      await Promise.all([loadShelf(shelf), loadStats()]);  // keep list + counts in sync
    } catch (error) {
      button.disabled = false;
      alert(`Action failed: ${error.message}`);
    }
  });
  return button;
}

// ---------- overview + tab counts ----------
async function loadStats() {
  try {
    const stats = await api("/stats");
    for (const [key, value] of Object.entries(stats)) {
      document.querySelectorAll(`#stat-${key}, #count-${key}`).forEach((node) => (node.textContent = value));
    }
  } catch {
    // counts are a nice-to-have: keep the old numbers if the call fails
  }
}

// ---------- light / dark theme ----------
function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  themeBtn.textContent = theme === "dark" ? "☀" : "🌙";
  localStorage.setItem("theme", theme);
}

// ---------- wire up events ----------
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
document.querySelectorAll("[data-sample]").forEach((button) =>
  button.addEventListener("click", () => {
    emailBox.value = SAMPLES[button.dataset.sample];
    emailBox.focus();
  }),
);
classifyBtn.addEventListener("click", classify);
emailBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && event.ctrlKey) classify();  // Ctrl+Enter shortcut
});
document.getElementById("clear-btn").addEventListener("click", () => {
  emailBox.value = "";
  resultBox.hidden = true;
});
themeBtn.addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
setTheme(localStorage.getItem("theme") || (prefersDark ? "dark" : "light"));
loadStats();