// ========== Tab Switching ==========
function switchTab(tab) {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(tc => tc.classList.remove('active'));

    if (tab === 'csv') {
        document.querySelectorAll('.tab')[0].classList.add('active');
        document.getElementById('csvTab').classList.add('active');
    } else {
        document.querySelectorAll('.tab')[1].classList.add('active');
        document.getElementById('imageTab').classList.add('active');
    }
}

// ========== CSV (Fake News) Analysis ==========
async function analyzeNews() {
    const text = document.getElementById("newsInput").value.trim();
    const btnText = document.getElementById("btnText");
    const btnLoader = document.getElementById("btnLoader");
    const resultCard = document.getElementById("resultCard");

    if (!text) {
        alert("Please paste a news article or headline first!");
        return;
    }

    btnText.textContent = "Analyzing...";
    btnLoader.classList.remove("hidden");
    resultCard.classList.add("hidden");

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text }),
        });

        const data = await response.json();

        if (data.error) {
            alert(data.error);
            return;
        }

        const pred = data.prediction;
        const icon = document.getElementById("resultIcon");
        const resultText = document.getElementById("resultText");

        if (pred === "REAL") {
            icon.className = "result-icon real";
            icon.textContent = "\u2713";
            resultText.textContent = "This appears to be REAL news";
            resultText.style.color = "#00d2ff";
        } else if (pred === "FAKE") {
            icon.className = "result-icon fake";
            icon.textContent = "\u2717";
            resultText.textContent = "This appears to be FAKE news";
            resultText.style.color = "#f5576c";
        } else {
            icon.className = "result-icon uncertain";
            icon.textContent = "?";
            resultText.textContent = "UNCERTAIN - Model is not confident enough";
            resultText.style.color = "#ffc107";
        }

        document.getElementById("confidenceValue").textContent = data.confidence + "%";
        document.getElementById("confidenceFill").style.width = data.confidence + "%";
        document.getElementById("realProb").textContent = data.real_prob + "%";
        document.getElementById("realFill").style.width = data.real_prob + "%";
        document.getElementById("fakeProb").textContent = data.fake_prob + "%";
        document.getElementById("fakeFill").style.width = data.fake_prob + "%";

        resultCard.classList.remove("hidden");
    } catch (error) {
        alert("Error analyzing news. Please try again.");
        console.error(error);
    } finally {
        btnText.textContent = "Analyze News";
        btnLoader.classList.add("hidden");
    }
}

// ========== Image (Digit) Canvas ==========
const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
let isDrawing = false;

// Setup canvas
ctx.fillStyle = "black";
ctx.fillRect(0, 0, canvas.width, canvas.height);
ctx.strokeStyle = "white";
ctx.lineWidth = 18;
ctx.lineCap = "round";
ctx.lineJoin = "round";

canvas.addEventListener("mousedown", (e) => {
    isDrawing = true;
    ctx.beginPath();
    ctx.moveTo(e.offsetX, e.offsetY);
});

canvas.addEventListener("mousemove", (e) => {
    if (!isDrawing) return;
    ctx.lineTo(e.offsetX, e.offsetY);
    ctx.stroke();
});

canvas.addEventListener("mouseup", () => { isDrawing = false; });
canvas.addEventListener("mouseleave", () => { isDrawing = false; });

// Touch support
canvas.addEventListener("touchstart", (e) => {
    e.preventDefault();
    isDrawing = true;
    const touch = e.touches[0];
    const rect = canvas.getBoundingClientRect();
    ctx.beginPath();
    ctx.moveTo(touch.clientX - rect.left, touch.clientY - rect.top);
});

canvas.addEventListener("touchmove", (e) => {
    e.preventDefault();
    if (!isDrawing) return;
    const touch = e.touches[0];
    const rect = canvas.getBoundingClientRect();
    ctx.lineTo(touch.clientX - rect.left, touch.clientY - rect.top);
    ctx.stroke();
});

canvas.addEventListener("touchend", () => { isDrawing = false; });

function clearCanvas() {
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    document.getElementById("digitResultCard").classList.add("hidden");
}

function getCanvasPixels() {
    // Downsample 280x280 canvas to 8x8 grid
    const pixels = [];
    const cellW = canvas.width / 8;
    const cellH = canvas.height / 8;
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    for (let row = 0; row < 8; row++) {
        for (let col = 0; col < 8; col++) {
            let sum = 0;
            let count = 0;
            const startX = Math.floor(col * cellW);
            const startY = Math.floor(row * cellH);
            const endX = Math.floor((col + 1) * cellW);
            const endY = Math.floor((row + 1) * cellH);

            for (let y = startY; y < endY; y++) {
                for (let x = startX; x < endX; x++) {
                    const idx = (y * canvas.width + x) * 4;
                    // Grayscale value (white = drawn)
                    sum += imageData.data[idx];
                    count++;
                }
            }

            // Scale to 0-16 range (sklearn digits dataset uses 0-16)
            pixels.push((sum / count / 255) * 16);
        }
    }
    return pixels;
}

async function predictDigit() {
    const pixels = getCanvasPixels();
    const btnText = document.getElementById("imgBtnText");
    const btnLoader = document.getElementById("imgBtnLoader");
    const resultCard = document.getElementById("digitResultCard");

    // Check if canvas is blank
    const totalBrightness = pixels.reduce((a, b) => a + b, 0);
    if (totalBrightness < 5) {
        alert("Please draw a digit first!");
        return;
    }

    btnText.textContent = "Predicting...";
    btnLoader.classList.remove("hidden");
    resultCard.classList.add("hidden");

    try {
        const response = await fetch("/predict-image", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pixels: pixels }),
        });

        const data = await response.json();

        if (data.error) {
            alert(data.error);
            return;
        }

        document.getElementById("digitIcon").textContent = data.prediction;
        document.getElementById("digitText").textContent = "Predicted: Digit " + data.prediction;
        document.getElementById("digitConfidence").textContent = data.confidence + "% confidence";

        const topDigits = document.getElementById("topDigits");
        topDigits.innerHTML = "";
        data.top_predictions.forEach((pred, i) => {
            const item = document.createElement("div");
            item.className = "digit-pred-item";
            item.innerHTML = `
                <span class="digit-pred-num">${pred.digit}</span>
                <div class="digit-pred-bar-bg">
                    <div class="digit-pred-bar" style="width: ${pred.probability}%"></div>
                </div>
                <span class="digit-pred-pct">${pred.probability}%</span>
            `;
            topDigits.appendChild(item);
        });

        resultCard.classList.remove("hidden");
    } catch (error) {
        alert("Error predicting digit. Please try again.");
        console.error(error);
    } finally {
        btnText.textContent = "Predict Digit";
        btnLoader.classList.add("hidden");
    }
}

// Keyboard shortcuts
document.getElementById("newsInput").addEventListener("keydown", function (e) {
    if (e.ctrlKey && e.key === "Enter") analyzeNews();
});
