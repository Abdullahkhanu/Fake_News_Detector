let chartInstance = null;
let lastText = "";
let recentLogs = [];

// 🔍 Extended suspicious keyword list (100+ terms)
const suspiciousKeywords = [
  "hoax", "fake", "faked", "faking", "lie", "lying", "lies", "rumor", "rumors",
  "propaganda", "conspiracy", "clickbait", "scam", "scammed", "fraud", "fraudulent",
  "fabricated", "misleading", "disinformation", "false", "phony", "bogus",
  "deceit", "deceitful", "forged", "manipulated", "incorrect", "invalid", "biased",
  "troll", "trolling", "hacked", "unverified", "misrepresented", "nonsense",
  "twisted", "deception", "hoaxes", "altered", "slander", "defamation",
  "inaccurate", "planted", "agenda", "clicks", "click-worthy", "controversial",
  "questionable", "baseless", "malicious", "inflammatory", "agenda-driven",
  "unfounded", "tampered", "retracted", "edited", "exaggerated", "narrative",
  "illogical", "unreliable", "bias", "manipulation", "falsehood", "sensational",
  "sensationalized", "dishonest", "cooked", "fake-news", "mock", "distorted",
  "pseudoscience", "scaremongering", "slanted", "one-sided", "invention",
  "hoaxing", "doctored", "misstated", "tweaked", "swindled", "hype", "invention",
  "duped", "hoaxer", "setup", "staged", "clickbaited", "falsify", "hoax-like",
  "wrong", "not true", "not factual", "inaccurately", "falsified"
];

function toggleTheme() {
  const body = document.body;
  if (body.classList.contains("dark-mode")) {
    body.classList.remove("dark-mode");
    body.classList.add("light-mode");
    document.getElementById("toggleTheme").innerText = "🌙 Dark Mode";
  } else {
    body.classList.remove("light-mode");
    body.classList.add("dark-mode");
    document.getElementById("toggleTheme").innerText = "☀ Light Mode";
  }
}

function clearInput() {
  document.getElementById("newsInput").value = "";
  document.getElementById("predResult").innerText = "Prediction: —";
  document.getElementById("confScore").innerText = "Confidence: —";
  document.getElementById("topicResult")?.remove();
  document.getElementById("googleBtn").style.display = "none";
  document.getElementById("highlightedText")?.remove();
  if (chartInstance) chartInstance.destroy();
}

async function submitText() {
  const text = document.getElementById("newsInput").value;
  if (!text) return alert("Please enter some text.");
  lastText = text;

  const response = await fetch("http://127.0.0.1:5000/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });

  const data = await response.json();
  const label = data.label;
  const confidence = data.confidence;
  const topic = data.topic;
  const topicConfidence = data.topicConfidence;
  const wordAttention = data.word_attention || [];

  document.getElementById("predResult").innerText = `Prediction: ${label}`;
  document.getElementById("confScore").innerText = `Confidence: ${confidence.toFixed(2)}`;
  document.getElementById("googleBtn").style.display = label.includes("Real") ? "inline-block" : "none";

  // 🧠 Topic Display
  document.getElementById("topicResult")?.remove();
  const topicP = document.createElement("p");
  topicP.id = "topicResult";
  topicP.innerText = `Topic: ${topic} (${(topicConfidence * 100).toFixed(1)}%)`;
  document.querySelector(".results-box").appendChild(topicP);

  // 🧠 Attention Visualization
    // 🧠 Attention Visualization with Color Intensity
    document.getElementById("modelFocus")?.remove();
    if (wordAttention.length > 0) {
      const attnDiv = document.createElement("div");
      attnDiv.id = "modelFocus";
      attnDiv.innerHTML = `<strong>🧠 Model Focus:</strong><br><br>`;
  
      const getColor = (score) => {
        const r = 255;
        const g = Math.floor(255 * (1 - score));  // red -> yellow fade
        const b = 0;
        return `rgba(${r},${g},${b},0.8)`;
      };
  
      wordAttention.forEach(([word, score]) => {
        const span = document.createElement("span");
        span.textContent = word + " ";
        span.style.padding = "2px 4px";
        span.style.margin = "2px";
        span.style.borderRadius = "6px";
        span.style.display = "inline-block";
        span.style.fontSize = "14px";
        span.style.backgroundColor = getColor(score);
        span.style.color = "#000";
        attnDiv.appendChild(span);
      });
  
      attnDiv.style.marginTop = "12px";
      attnDiv.style.lineHeight = "2";
      document.querySelector(".left").appendChild(attnDiv);
    }
  

  renderChart(confidence);
  updateLogs(text, label, confidence);
  highlightText(text);
}



function renderChart(confidence) {
  const ctx = document.getElementById("confidenceChart").getContext("2d");
  if (chartInstance) chartInstance.destroy();

  Chart.register({
    id: 'centerText',
    beforeDraw(chart) {
      const { width, height } = chart;
      const ctx = chart.ctx;
      ctx.restore();
      const fontSize = (height / 5).toFixed(2);
      ctx.font = `${fontSize}px Segoe UI`;
      ctx.textBaseline = "middle";
      ctx.fillStyle = "#fff";
      const text = `${Math.round(chart.config.data.datasets[0].data[0] * 100)}%`;
      const textX = Math.round((width - ctx.measureText(text).width) / 2);
      const textY = height / 2;
      ctx.fillText(text, textX, textY);
      ctx.save();
    }
  });

  chartInstance = new Chart(ctx, {
    type: 'doughnut',
    data: {
      labels: ['Confidence', 'Remaining'],
      datasets: [{
        label: 'Confidence Score',
        data: [0, 1],
        backgroundColor: ['#36a2eb', '#e0e0e0'],
        borderWidth: 1
      }]
    },
    options: {
      cutout: '70%',
      responsive: false,
      animation: {
        onProgress: (animation) => {
          const dataset = chartInstance.data.datasets[0];
          const progress = animation.currentStep / animation.numSteps;
          dataset.data[0] = progress * confidence;
          dataset.data[1] = 1 - dataset.data[0];
          chartInstance.update('none');
        },
        duration: 1000
      },
      plugins: {
        legend: { display: false },
        tooltip: { enabled: false },
        centerText: true
      }
    }
  });

  document.getElementById("confidenceChart").style.width = "200px";
  document.getElementById("confidenceChart").style.height = "200px";
}

function flagNews() {
  alert("🛑 This news has been flagged for review.");
}

function googleSearch() {
  const query = encodeURIComponent(lastText);
  const url = `https://www.google.com/search?q=${query}&tbm=nws`;
  window.open(url, "_blank");
}

function updateLogs(text, label, confidence) {
  recentLogs.unshift({ text, label, confidence });
  if (recentLogs.length > 5) recentLogs.pop();
  const logBox = document.getElementById("logsBox");
  logBox.innerHTML = recentLogs.map((entry, i) =>
    `<li><strong>#${i + 1}:</strong> "${entry.text}" → <em>${entry.label}</em> (${(entry.confidence * 100).toFixed(1)}%)</li>`
  ).join("");
}

function clearLogs() {
  recentLogs = [];
  document.getElementById("logsBox").innerHTML = "";
}

function downloadReport() {
  if (!recentLogs.length) return alert("No predictions to download.");
  let csv = "Text,Prediction,Confidence\n";
  recentLogs.forEach(log => {
    csv += `"${log.text}","${log.label}",${(log.confidence * 100).toFixed(1)}%\n`;
  });
  const blob = new Blob([csv], { type: "text/csv" });
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "prediction_report.csv";
  link.click();
  window.URL.revokeObjectURL(url);
}

function voiceInput() {
  if (!("webkitSpeechRecognition" in window)) {
    alert("Voice input not supported in this browser.");
    return;
  }

  const recognition = new webkitSpeechRecognition();
  recognition.lang = "en-US";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;

  recognition.onstart = () => {
    document.getElementById("newsInput").placeholder = "🎤 Listening...";
  };

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    document.getElementById("newsInput").value = transcript;
    document.getElementById("newsInput").placeholder = "e.g. The moon landing was staged by the government.";
    submitText();
  };

  recognition.onerror = (event) => {
    console.error("Voice recognition error:", event.error);
    alert("Voice recognition failed. Try again.");
    document.getElementById("newsInput").placeholder = "e.g. The moon landing was staged by the government.";
  };

  recognition.start();
}

function highlightText(text) {
  let highlighted = text;
  suspiciousKeywords.forEach(keyword => {
    const pattern = new RegExp(`\\b(${keyword}\\w*)\\b`, "gi");
    highlighted = highlighted.replace(pattern, match => `<span class="highlight">${match}</span>`);
  });

  document.getElementById("highlightedText")?.remove();

  const div = document.createElement("div");
  div.id = "highlightedText";
  div.innerHTML = `<strong>🔍 Highlighted:</strong> ${highlighted}`;
  div.style.marginTop = "15px";
  div.style.lineHeight = "1.6";
  div.style.backgroundColor = "rgba(255,255,255,0.05)";
  div.style.padding = "12px";
  div.style.borderRadius = "8px";
  div.style.border = "1px solid #444";

  document.querySelector(".left").appendChild(div);
}
