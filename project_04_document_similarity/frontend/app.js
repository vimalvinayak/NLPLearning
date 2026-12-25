// The web page: sends the question to the API and shows the clauses that come back.

const form = document.getElementById("search-form");
const questionBox = document.getElementById("question");
const searchButton = document.getElementById("search-btn");
const answerBox = document.getElementById("answer");


// Makes one HTML element with text inside. textContent never runs the text as code, so it is safe.
function makeElement(tag, text, className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  element.className = className;
  return element;
}


// Makes a clause type easy to read: "base-salary" becomes "Base salary".
function readableType(clauseType) {
  const words = clauseType.replace(/[-_]/g, " ");
  return words[0].toUpperCase() + words.slice(1);
}


// Sends the question to POST /search and gives back the answer.
async function askApi(question) {
  // search_clauses() is in src/api/app.py | in: {question} | out: {found, unknown_words, results}
  const response = await fetch("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question: question }),
  });
  if (!response.ok) {
    throw new Error(`The server answered with error ${response.status}.`);
  }
  return response.json();
}


// Builds one clause: type and score on the left, the text on the right.
function makeClause(result) {
  const clause = makeElement("article", "", "clause");

  const side = makeElement("div", "");
  side.append(makeElement("h2", readableType(result.clause_type)));
  side.append(makeElement("p", `Similarity ${result.score.toFixed(2)}`, "muted"));

  const copyButton = makeElement("button", "Copy text", "small");
  copyButton.addEventListener("click", async () => {
    await navigator.clipboard.writeText(result.clause_text);
    copyButton.textContent = "Copied";
  });
  side.append(copyButton);

  clause.append(side, makeElement("p", result.clause_text, "clause-text"));
  return clause;
}


// Shows the whole answer: a "no good match" message, or the list of clauses.
function showAnswer(answer) {
  answerBox.replaceChildren();  // remove the old answer

  if (!answer.found) {
    answerBox.append(makeElement("h2", "No good match in our contracts"));
    answerBox.append(makeElement("p", "Try the words a contract would use, such as \"terminate\" or \"salary\"."));
  }
  if (answer.unknown_words.length > 0) {
    answerBox.append(makeElement("p", `Words our contracts rarely use: ${answer.unknown_words.join(", ")}`, "muted"));
  }
  for (const result of answer.results) {
    answerBox.append(makeClause(result));
  }
}


// Runs one search from start to end.
async function search() {
  const question = questionBox.value.trim();
  if (question === "") {
    questionBox.focus();
    return;
  }

  searchButton.disabled = true;  // stops a double click
  try {
    showAnswer(await askApi(question));
  } catch (error) {
    answerBox.replaceChildren(makeElement("p", `Search failed. ${error.message}`, "error"));
  }
  searchButton.disabled = false;
}


// "Find clauses" button: search without reloading the page.
form.addEventListener("submit", (event) => {
  event.preventDefault();
  search();
});

// Enter searches, Shift + Enter makes a new line.
questionBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    search();
  }
});

// Example buttons: put the text in the box and search.
for (const button of document.querySelectorAll(".example")) {
  button.addEventListener("click", () => {
    questionBox.value = button.textContent;
    search();
  });
}