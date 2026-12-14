// Frontend logic: send the review to the API and show the answer.
const LOW_CONFIDENCE = 0.5;

const reviewBox = document.getElementById("review");
const analyzeBtn = document.getElementById("analyze-btn");
const resultBox = document.getElementById("result");

function showResult(message, cssClass) {
  resultBox.textContent = message;
  resultBox.className = `result ${cssClass}`;
}

async function analyzeReview() {
  const text = reviewBox.value.trim();
  if (!text) {
    showResult("Please type a review first.", "error");
    return;
  }

  analyzeBtn.disabled = true;
  analyzeBtn.textContent = "Analyzing...";

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: text }),
    });
    if (!response.ok) {
      throw new Error(`Server error ${response.status}`);
    }
    const data = await response.json();
    const percent = Math.round(data.confidence * 100);
    let message = `${data.sentiment.toUpperCase()} (${percent}% confidence)`;
    if (data.confidence < LOW_CONFIDENCE) {
      message += " - low confidence, please check manually";
    }
    showResult(message, data.sentiment);
  } catch (error) {
    showResult(`Could not analyze: ${error.message}`, "error");
  } finally {
    analyzeBtn.disabled = false;
    analyzeBtn.textContent = "Analyze";
  }
}

analyzeBtn.addEventListener("click", analyzeReview);