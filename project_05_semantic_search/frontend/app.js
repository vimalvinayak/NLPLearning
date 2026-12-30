// The web page: sends the question to the API and shows the articles that come back.

const form = document.getElementById("search-form");
const questionBox = document.getElementById("question");
const categoryList = document.getElementById("category");
const topKList = document.getElementById("top-k");
const searchButton = document.getElementById("search-btn");
const answerBox = document.getElementById("answer");


// Makes one HTML element with text inside. textContent never runs the text as code, so it is safe.
function makeElement(tag, text, className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  element.className = className;
  return element;
}


// Runs once when the page opens: gets the category names and puts them in the list.
async function loadCategories() {
  // list_categories() is in src/api/app.py | in: nothing | out: list of category names
  const response = await fetch("/categories");
  const categories = await response.json();
  for (const category of categories) {
    categoryList.append(makeElement("option", category));
  }
}


// Sends the question to POST /search and gives back the answer.
async function askApi(question, category, topK) {
  // search_articles() is in src/api/app.py | in: {question, category, top_k} | out: {searched_for, found, results}
  const response = await fetch("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: question, category: category, top_k: topK }),
  });
  if (!response.ok) {
    throw new Error(`The server answered with error ${response.status}.`);
  }
  return response.json();
}


// Builds one article: title, details, 2 lines of text and a "Read more" button.
function makeArticle(result) {
  const article = makeElement("article", "", "article");
  const details = `${result.category} | ${result.document_id} | Score ${result.score.toFixed(2)}`;
  const text = makeElement("p", result.content, "text");

  const moreButton = makeElement("button", "Read more", "link");
  moreButton.addEventListener("click", () => {
    const isOpen = text.classList.toggle("open");  // adds "open", or removes it if it is there
    moreButton.textContent = isOpen ? "Show less" : "Read more";
  });

  article.append(makeElement("h2", result.title), makeElement("p", details, "muted"), text, moreButton);
  return article;
}


// Shows the whole answer: a "no good match" message, or the list of articles.
function showAnswer(answer) {
  answerBox.replaceChildren();  // remove the old answer

  if (!answer.found) {
    answerBox.append(makeElement("h2", "No good match in our articles"));
    answerBox.append(makeElement("p", "Try asking with different words."));
    return;
  }
  answerBox.append(makeElement("p", `Searched for: ${answer.searched_for}`, "muted"));
  for (const result of answer.results) {
    answerBox.append(makeArticle(result));
  }
}


// Runs one search from start to end.
async function search() {
  const question = questionBox.value.trim();
  if (question === "") {
    questionBox.focus();
    return;
  }
  const category = categoryList.value || null;  // "" (All categories) becomes null
  const topK = Number(topKList.value);          // the list gives text, the API needs a number

  searchButton.disabled = true;  // stops a double click
  try {
    showAnswer(await askApi(question, category, topK));
  } catch (error) {
    answerBox.replaceChildren(makeElement("p", `Search failed. ${error.message}`, "error"));
  }
  searchButton.disabled = false;
}


// "Search" button or Enter: search without reloading the page.
form.addEventListener("submit", (event) => {
  event.preventDefault();
  search();
});

// Example buttons: put the text in the box and search.
for (const button of document.querySelectorAll(".example")) {
  button.addEventListener("click", () => {
    questionBox.value = button.textContent;
    search();
  });
}

loadCategories();