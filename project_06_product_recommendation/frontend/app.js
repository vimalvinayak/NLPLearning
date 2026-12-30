// The web page: the customer types a text or clicks a product, and similar products appear.

const form = document.getElementById("search-form");
const textBox = document.getElementById("text");
const answerBox = document.getElementById("answer");


// Makes one HTML element with text inside. textContent never runs the text as code, so it is safe.
function makeElement(tag, text, className = "") {
  const element = document.createElement(tag);
  element.textContent = text;
  element.className = className;
  return element;
}


// Makes the picture of a product.
function makePicture(product) {
  const picture = document.createElement("img");
  picture.src = product.image;
  picture.alt = "";  // empty, because the name is written next to the picture
  return picture;
}


// Calls one address of our API and gives back the answer.
async function callApi(address, options) {
  const response = await fetch(address, options);
  if (!response.ok) {
    throw new Error(`The server answered with error ${response.status}.`);
  }
  return response.json();
}


// Builds one product that the customer can click: picture, name, category and score.
function makeCard(product) {
  const percent = Math.round(product.score * 100);  // 0.94 becomes 94
  const score = makeElement("span", `${percent}% similar`, "score");
  score.style.setProperty("--score", `${percent}%`);  // style.css draws a line with this length

  const name = makeElement("span", product.name, "name");
  name.title = product.name;  // the full name appears when the mouse stays on it

  const card = makeElement("button", "", "card");
  card.append(makePicture(product), name, makeElement("span", product.category, "category"), score);
  card.addEventListener("click", () => run(() => showSimilar(product)));
  return card;
}


// Shows a title and the products below it. The old answer goes away.
function showProducts(title, products) {
  const grid = makeElement("div", "", "grid");
  for (const product of products) {
    grid.append(makeCard(product));
  }
  answerBox.replaceChildren(makeElement("h2", title), grid);
}


// Way 1: the customer typed a text.
async function searchText(text) {
  // search_products() is in src/api/app.py | in: {text} | out: {searched_for, results}
  const answer = await callApi("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: text }),
  });

  if (answer.results.length === 0) {
    showProducts("No product found. Try other words.", []);
    return;
  }
  showProducts(`Results for “${answer.searched_for}”`, answer.results);
}


// Way 2: the customer clicked a product.
async function showSimilar(product) {
  // similar_products() is in src/api/app.py | in: product ID | out: {searched_for, results}
  const answer = await callApi(`/products/${product.product_id}/similar`);
  showProducts("Similar products", answer.results);

  // Put the clicked product above the list
  const words = makeElement("div", "");
  words.append(
    makeElement("p", "You clicked", "category"),
    makeElement("h2", product.name),
    makeElement("p", product.category, "category"),
  );
  const clicked = makeElement("section", "", "clicked");
  clicked.append(makePicture(product), words);
  answerBox.prepend(clicked);
  window.scrollTo({ top: 0, behavior: "smooth" });
}


// Runs one action. If the server has a problem, the customer sees a message and not an empty page.
async function run(action) {
  document.body.classList.add("searched");  // style.css makes the big start screen small
  try {
    await action();
  } catch (error) {
    answerBox.replaceChildren(makeElement("h2", `Something went wrong. ${error.message}`));
  }
}


// "Search" button or Enter: search without reloading the page.
form.addEventListener("submit", (event) => {
  event.preventDefault();
  const text = textBox.value.trim();
  if (text === "") {
    textBox.focus();
    return;
  }
  run(() => searchText(text));
});
