const fileInput = document.getElementById('file-input');
const dropZone = document.getElementById('drop-zone');
const previewContainer = document.getElementById('preview-container');
const imagePreview = document.getElementById('image-preview');
const actionSection = document.getElementById('action-section');
const analyzeBtn = document.getElementById('analyze-btn');
const resultsDiv = document.getElementById('results');
const loadingDiv = document.getElementById('loading');

// Handle File Selection
fileInput.addEventListener('change', handleFileSelect);

function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file) {
        showPreview(file);
    }
}

// Drag and Drop Effects
dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});

dropZone.addEventListener('dragleave', () => {
    dropZone.classList.remove('dragover');
});

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (file && file.type.startsWith('image/')) {
        fileInput.files = e.dataTransfer.files; // Update input
        showPreview(file);
    }
});

function showPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        previewContainer.style.display = 'block';
        actionSection.style.display = 'block';
        resultsDiv.style.display = 'none'; // Hide previous results
    };
    reader.readAsDataURL(file);
}

// Analyze Button Click
analyzeBtn.addEventListener('click', async () => {
    const file = fileInput.files[0];
    if (!file) return;

    // Show loading
    loadingDiv.style.display = 'block';
    resultsDiv.style.display = 'none';
    analyzeBtn.disabled = true;

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            displayResults(data);
        } else {
            alert('Error: ' + data.error);
        }

    } catch (error) {
        console.error('Error:', error);
        alert('An error occurred while analyzing the image.');
    } finally {
        loadingDiv.style.display = 'none';
        analyzeBtn.disabled = false;
    }
});

function displayResults(data) {
    resultsDiv.innerHTML = '';
    const solution = data.solution;

    let html = `
        <div class="result-card">
            <div class="top-prediction">
                <span class="prediction-label">${formatLabel(data.prediction)}</span>
                <span class="confidence-score">${(data.confidence * 100).toFixed(1)}%</span>
            </div>
            <div class="bar-container">
                <div class="bar-fill" style="width: ${data.confidence * 100}%"></div>
            </div>
        </div>

        <div class="result-card solution-card">
            <h3>🔍 Diagnosis & Treatment</h3>
            <div class="solution-item">
                <strong>Cause:</strong>
                <p>${solution.cause}</p>
            </div>
            <div class="solution-item">
                <strong>Solution:</strong>
                <p>${solution.solution}</p>
            </div>
            <div class="solution-item">
                <strong>Prevention:</strong>
                <p>${solution.prevention}</p>
            </div>
        </div>

        <div class="result-card feedback-card" id="feedback-section">
            <h3>Was this correct?</h3>
            <p>Help us improve the AI by verifying this result.</p>
            <div class="feedback-buttons">
                <button onclick="sendFeedback('${data.scan_id}', '${data.prediction}', true)" class="btn-feedback btn-yes">Yes, Correct</button>
                <button onclick="showCorrectionUI('${data.scan_id}')" class="btn-feedback btn-no">No, Incorrect</button>
            </div>
            
            <div id="correction-ui" style="display:none; margin-top: 1rem;">
                <select id="correction-select" style="width: 100%; padding: 0.5rem; border-radius: 8px; margin-bottom: 0.5rem;">
                    <option value="">Select Correct Disease...</option>
                    ${ALL_LABELS.map(label => `<option value="${label}">${formatLabel(label)}</option>`).join('')}
                </select>
                <button onclick="submitCorrection('${data.scan_id}')" class="btn-submit-correction">Submit Correction</button>
            </div>
        </div>

        <div class="other-predictions">
            <h4>Alternative Matches</h4>
            ${data.sorted_predictions.slice(1, 4).map(p => `
                <div class="prediction-item">
                    <span>${formatLabel(p.label)}</span>
                    <span>${(p.confidence * 100).toFixed(1)}%</span>
                </div>
            `).join('')}
        </div>
    `;

    resultsDiv.innerHTML = html;
    resultsDiv.style.display = 'block';
}

function formatLabel(label) {
    if (!label) return '';
    return label.replace(/___/g, ' - ').replace(/_/g, ' ');
}

// Window functions for HTML onclick events
window.sendFeedback = async function (scanId, label, isCorrect) {
    try {
        const response = await fetch('/feedback', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                scan_id: scanId,
                correct_label: label
            })
        });

        if (response.ok) {
            document.getElementById('feedback-section').innerHTML = `
                <div class="alert alert-success">
                    <i class="fas fa-check-circle"></i> Thank you! Your feedback helps the model learn.
                </div>
            `;
        }
    } catch (error) {
        console.error('Error sending feedback:', error);
    }
};

window.showCorrectionUI = function (scanId) {
    document.getElementById('correction-ui').style.display = 'block';
};

window.submitCorrection = function (scanId) {
    const select = document.getElementById('correction-select');
    const correctLabel = select.value;
    if (correctLabel) {
        sendFeedback(scanId, correctLabel, false);
    }
};
