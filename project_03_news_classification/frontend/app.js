// Frontend logic: send stories to the API, show the feeds, let the editor decide.
const REVIEW_LIMIT = 0.7;  // keep equal to REVIEW_THRESHOLD in config.py
const SECTIONS = ["automobile", "entertainment", "politics", "science", "sports", "technology", "world"];
const FEEDS = [...SECTIONS, "rejected"];

const SAMPLES = {
  cricket: "Virat Kohli hits a century as India beat Australia by six wickets",
  vaccine: "Scientists find a new Covid vaccine works in 90% of patients, says WHO",
  wedding: "Actor marries cricket captain in a private wedding in Goa",
  pasta: "Boil pasta for ten minutes, add garlic and serve hot",
};

const byId = (id) => document.getElementById(id);
const percent = (value) => `${Math.round(value * 100)}%`;
let currentTab = "new";
let currentFeed = "sports";

// ---------- helpers ----------
async function api(path, method = "GET", body) {
  const response = await fetch(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: body && JSON.stringify(body),
  });
  if (!response.ok) throw new Error(`server error ${response.status}`);
  return response.json();
}

// Build an element with TEXT only (textContent never runs HTML, so it is XSS-safe)
function el(tag, className = "", text = "", feed) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  if (feed) node.dataset.feed = feed;  // gives the node its section color
  return node;
}

function feedName(feed) {
  return feed === "rejected" ? "Not news" : feed[0].toUpperCase() + feed.slice(1);
}

function bar(feed, share, value) {
  const row = el("div", "bar", "", feed);
  const track = el("div", "track");
  const fill = el("div", "fill");
  fill.style.width = percent(share);
  track.append(fill);
  row.append(el("span", "", feedName(feed)), track, el("span", "value", value));
  return row;
}

// ---------- one story ----------
function confidenceBars(story) {
  const box = el("div");
  for (const { category, confidence } of story.top_categories) {
    if (confidence === 0) continue;
    const row = bar(category, confidence, percent(confidence));
    const limit = el("div", "limit");
    limit.style.left = percent(REVIEW_LIMIT);
    limit.title = "70%: below this line an editor decides";
    row.querySelector(".track").append(limit);
    box.append(row);
  }
  return box;
}

// Buttons for the model's best guesses (only while waiting) + a list with every other section
function feedPicker(story, onDone) {
  const choose = async (feed) => {
    try {
      onDone(await api(`/articles/${story.id}`, "PATCH", { feed }));
    } catch (error) {
      box.append(el("span", "error", `Could not save: ${error.message}`));
    }
  };
  const guesses = story.feed ? [] : story.top_categories.filter((item) => item.confidence >= 0.05);
  const guessed = guesses.map((item) => item.category);

  const box = el("div", "row picker");
  for (const feed of guessed) {
    const button = el("button", "btn", feedName(feed), feed);
    button.addEventListener("click", () => choose(feed));
    box.append(button);
  }
  const select = el("select");
  select.setAttribute("aria-label", "Choose a section");
  select.append(new Option(story.feed ? "Move to..." : "Other section...", ""));
  FEEDS.filter((feed) => feed !== story.feed && !guessed.includes(feed))
    .forEach((feed) => select.append(new Option(feedName(feed), feed)));
  select.addEventListener("change", () => choose(select.value));
  box.append(select);
  return box;
}

function storyCard(story, onDone) {
  const card = el("article", "story", "", story.feed || "waiting");
  const who = { editor: "chosen by the editor", model: `model ${percent(story.confidence)} sure` };
  const time = new Date(`${story.created_at.replace(" ", "T")}Z`).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

  card.append(
    el("div", "section-name", story.feed ? feedName(story.feed) : "Waiting for the editor"),
    el("p", "story-text", story.text),
    el("p", "muted", `${who[story.decided_by] || "model not sure"} · ${time}`),
  );
  if (story.decided_by !== "editor") card.append(confidenceBars(story));
  if (story.key_words.length) {
    const words = el("div", "row picker");
    words.append(el("span", "muted", "Words that decided it:"), ...story.key_words.map((word) => el("span", "word", word)));
    card.append(words);
  }
  card.append(feedPicker(story, onDone));
  return card;
}

// ---------- pages ----------
async function classify() {
  const text = byId("story-text").value.trim();
  if (!text) return byId("story-text").focus();
  byId("send-btn").disabled = true;
  try {
    showResult(await api("/articles", "POST", { text }));
  } catch (error) {
    byId("result").replaceChildren(el("p", "error", `Could not classify the story: ${error.message}`));
  }
  byId("send-btn").disabled = false;
}

function showResult(story) {
  byId("result").replaceChildren(storyCard(story, showResult));
  loadStats();
}

async function loadList(box, path, emptyText) {
  try {
    const stories = await api(path);
    const cards = stories.map((story) => storyCard(story, refresh));
    box.replaceChildren(...(cards.length ? cards : [el("p", "muted", emptyText)]));
  } catch (error) {
    box.replaceChildren(el("p", "error", `Could not load the stories: ${error.message}`));
  }
}

async function loadStats() {
  const counts = await api("/stats").catch(() => null);
  if (!counts) return;  // keep the old numbers if the call fails
  byId("count-review").textContent = counts.review;

  byId("feed-chips").replaceChildren(...FEEDS.map((feed) => {
    const chip = el("button", "btn small", `${feedName(feed)} ${counts[feed]}`, feed);
    chip.setAttribute("aria-pressed", feed === currentFeed);
    chip.addEventListener("click", () => { currentFeed = feed; refresh(); });
    return chip;
  }));

  const highest = Math.max(1, ...FEEDS.map((feed) => counts[feed]));
  byId("overview-bars").replaceChildren(...FEEDS.map((feed) => bar(feed, counts[feed] / highest, counts[feed])));
}

function refresh() {
  if (currentTab === "feeds") loadList(byId("feed-list"), `/feeds/${currentFeed}`, "No stories in this section yet.");
  if (currentTab === "review") loadList(byId("review-list"), "/review", "Nothing is waiting. All stories have a section.");
  loadStats();
}

function showTab(name) {
  currentTab = name;
  document.querySelectorAll(".panel").forEach((panel) => { panel.hidden = panel.id !== name; });
  document.querySelectorAll(".tab").forEach((tab) => tab.setAttribute("aria-current", tab.dataset.tab === name ? "page" : "false"));
  refresh();
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  byId("theme-btn").textContent = theme === "dark" ? "Light mode" : "Dark mode";
  localStorage.setItem("theme", theme);
}

// ---------- wire up events ----------
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
document.querySelectorAll("[data-sample]").forEach((button) =>
  button.addEventListener("click", () => { byId("story-text").value = SAMPLES[button.dataset.sample]; classify(); }));
byId("send-btn").addEventListener("click", classify);
byId("story-text").addEventListener("keydown", (event) => { if (event.ctrlKey && event.key === "Enter") classify(); });
byId("theme-btn").addEventListener("click", () =>
  setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));

setTheme(localStorage.getItem("theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
showTab("new");