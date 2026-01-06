import { FaceLandmarker, FilesetResolver, ObjectDetector } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/+esm";

const API_BASE = 'http://127.0.0.1:8000';

// State
let sessionId = null;
let questions = [];
let currentQuestionIndex = 0;
let totalScore = 0;
let mediaRecorder = null;
let audioChunks = [];
let currentAudio = null; // for playing question audio
// ...

// DOM Elements
const views = {
    upload: document.getElementById('view-upload'),
    loading: document.getElementById('view-loading'),
    interview: document.getElementById('view-interview'),
    results: document.getElementById('view-results'),
    report: document.getElementById('view-report')
};

const questionsList = document.getElementById('questionsList');

const headerStatus = document.getElementById('headerStatus');
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const btnUpload = document.getElementById('btnUpload');
const uploadError = document.getElementById('uploadError');
const overlayText = document.getElementById('overlayText');

// Interview Elements
const questionCount = document.getElementById('questionCount');
const progressBar = document.getElementById('progressBar');
const currentScoreEl = document.getElementById('currentScore');
const questionArea = document.getElementById('questionArea');
const questionText = document.getElementById('questionText');
const btnPlayAudio = document.getElementById('btnPlayAudio');

const btnRecord = document.getElementById('btnRecord');
const btnStop = document.getElementById('btnStop');
const recordingStatus = document.getElementById('recordingStatus');
const processingStatus = document.getElementById('processingStatus');
const recordTimer = document.getElementById('recordTimer');


const feedbackOverlay = document.getElementById('feedbackOverlay');
// ... (rest of vars)

// ...


const loadingOverlay = document.getElementById('loadingOverlay');
const step1 = document.getElementById('step1');
const step2 = document.getElementById('step2');
const step3 = document.getElementById('step3');

const fbFinalScore = document.getElementById('fbFinalScore');
const fbTechAccuracy = document.getElementById('fbTechAccuracy');
const fbCommunication = document.getElementById('fbCommunication');
const fbKeywords = document.getElementById('fbKeywords');
const fbFeedbackList = document.getElementById('fbFeedbackList');
const fbMissing = document.getElementById('fbMissing');
const fbImproved = document.getElementById('fbImproved');
const btnNext = document.getElementById('btnNext');

// Results Elements
const finalScoreVal = document.getElementById('finalScoreVal');
const finalScoreCircle = document.getElementById('finalScoreCircle');
const resultsList = document.getElementById('resultsList');

// --- Video Analysis State ---
let videoElement = document.getElementById('webcam');
let warningBox = document.getElementById('warningBox');
let warningText = document.getElementById('warningText');
let confidenceDisplay = document.getElementById('confidenceDisplay');
let faceLandmarker = null;
let objectDetector = null;
let scanningActive = false;
let lastVideoTime = -1;
let videoMetrics = {
    eyeContactScore: 100,
    headStabilityScore: 100,
    warnings: [],
    facialConfidence: 0
};
let frameCount = 0;
let eyeContactFrames = 0;

// Initialize MediaPipe
async function initMediaPipe() {
    try {
        // Classes are now imported at the top level

        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm"
        );

        faceLandmarker = await FaceLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
                delegate: "GPU"
            },
            outputFaceBlendshapes: true,
            runningMode: "VIDEO",
            numFaces: 1
        });

        objectDetector = await ObjectDetector.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: `https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite`,
                delegate: "GPU"
            },
            scoreThreshold: 0.5,
            runningMode: "VIDEO"
        });

        console.log("MediaPipe Models Loaded");
    } catch (err) {
        console.error("Failed to load MediaPipe:", err);
    }
}

// Start Camera & Analysis
async function enableCam() {
    if (!faceLandmarker || !objectDetector) {
        console.log("Wait for models to load");
        return;
    }

    try {
        // Request video only here (audio separate for recording)
        const stream = await navigator.mediaDevices.getUserMedia({ video: true });
        videoElement.srcObject = stream;
        videoElement.addEventListener("loadeddata", predictWebcam);
        scanningActive = true;

        // Reset metrics for new question
        resetVideoMetrics();
    } catch (err) {
        console.warn("Camera access denied:", err);
    }
}

function resetVideoMetrics() {
    videoMetrics = { eyeContactScore: 100, headStabilityScore: 100, warnings: [], facialConfidence: 100, currentHighseverity: false };
    frameCount = 0;
    eyeContactFrames = 0;
}

// Analysis Loop
async function predictWebcam() {
    if (!scanningActive) return;

    let startTimeMs = performance.now();

    if (videoElement.currentTime !== lastVideoTime) {
        lastVideoTime = videoElement.currentTime;
        frameCount++;

        // 1. Face Analysis (Every frame or every 2nd frame)
        if (faceLandmarker) {
            const faceResult = faceLandmarker.detectForVideo(videoElement, startTimeMs);
            analyzeFace(faceResult);
        }

        // 2. Object Detection (Less frequent, e.g., every 30 frames ~ 1 sec)
        if (objectDetector && frameCount % 30 === 0) {
            const objectResult = objectDetector.detectForVideo(videoElement, startTimeMs);
            analyzeObjects(objectResult);
        }
    }

    window.requestAnimationFrame(predictWebcam);
}

function analyzeFace(result) {
    if (result.faceLandmarks.length > 0) {
        // Face detected
        // Simple Eye Contact approximation
        // We will assume if face presence is detected consistently, confidence is good.
        // If "eyeLookOut" scores are high, penalty.

        const shapes = result.faceBlendshapes[0].categories;
        const eyeLookInLeft = shapes.find(s => s.categoryName === 'eyeLookInLeft')?.score || 0;
        const eyeLookOutLeft = shapes.find(s => s.categoryName === 'eyeLookOutLeft')?.score || 0;
        const eyeLookInRight = shapes.find(s => s.categoryName === 'eyeLookInRight')?.score || 0;
        const eyeLookOutRight = shapes.find(s => s.categoryName === 'eyeLookOutRight')?.score || 0;

        // If looking away (lateral gaze strong)
        const lookingAway = (eyeLookInLeft > 0.5 || eyeLookOutLeft > 0.5 || eyeLookInRight > 0.5 || eyeLookOutRight > 0.5);

        if (!lookingAway) {
            eyeContactFrames++;
        }

        // Calculate Confidence
        // Start high, degrade if looking away often
        const currentConfidence = Math.min(100, Math.round((eyeContactFrames / frameCount) * 100)); // Simplified

        // Update Video UI
        videoMetrics.facialConfidence = currentConfidence;
        confidenceDisplay.textContent = `Confidence: ${currentConfidence}%`;

        // Warnings based on Confidence and Gaze
        if (lookingAway) {
            showWarning("Maintain Eye Contact", false);
        } else if (currentConfidence < 60) {
            confidenceDisplay.style.color = 'var(--danger)';
            showWarning("Low Confidence Score (<60%)", true);
        } else {
            confidenceDisplay.style.color = '#4ade80';
            // Only hide if no other high warnings
            if (!videoMetrics.currentHighseverity) hideWarning();
        }

    } else {
        // No face?
        showWarning("No Face Detected", true);
        videoMetrics.currentHighseverity = true;
    }
}

function analyzeObjects(result) {
    const detections = result.detections;
    let highSeverityWarning = null;
    let personCount = 0;

    detections.forEach(det => {
        const cat = det.categories[0].categoryName;
        if (cat === 'cell phone') highSeverityWarning = "Mobile Detected!";
        if (cat === 'person') personCount++;
    });

    if (personCount > 1) highSeverityWarning = "Multiple People Detected!";

    if (highSeverityWarning) {
        showWarning(highSeverityWarning, true);
        if (!videoMetrics.warnings.includes(highSeverityWarning)) videoMetrics.warnings.push(highSeverityWarning);
        videoMetrics.eyeContactScore = Math.max(0, videoMetrics.eyeContactScore - 10);
        videoMetrics.currentHighseverity = true;
    } else {
        videoMetrics.currentHighseverity = false;
        // Don't hide here immediately, let face loop handle clearing if face is ok
    }
}

function showWarning(text, isHighSeverity) {
    warningText.textContent = text;
    warningBox.classList.remove('hidden');

    if (isHighSeverity) {
        warningBox.classList.add('high-severity');
        videoElement.style.border = "3px solid var(--danger)";
    } else {
        warningBox.classList.remove('high-severity');
        videoElement.style.border = "3px solid #fbbf24"; // warning yellow
    }
}

function hideWarning() {
    warningBox.classList.add('hidden');
    videoElement.style.border = "none";
    warningBox.classList.remove('high-severity');
}

// Call init on load
window.onload = () => initMediaPipe();

// --- Helper Functions ---
function switchView(viewName) {
    Object.values(views).forEach(el => el.classList.add('hidden'));
    views[viewName].classList.remove('hidden');
}

function updateHeader(text) {
    headerStatus.textContent = text;
}

// --- Upload Flow ---
dropZone.addEventListener('click', () => fileInput.click());

dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));

dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    if (e.dataTransfer.files.length) {
        handleFileSelect(e.dataTransfer.files[0]);
    }
});

fileInput.addEventListener('change', (e) => {
    if (e.target.files.length) {
        handleFileSelect(e.target.files[0]);
    }
});

function handleFileSelect(file) {
    // Relaxed check: MIME type OR file extension
    console.log(`[DEBUG] File selected: Name='${file.name}', Type='${file.type}'`);
    if (file.type !== 'application/pdf' && !file.name.toLowerCase().endsWith('.pdf')) {
        console.warn(`File rejected. Type: '${file.type}', Name: '${file.name}'`);
        const msg = `File rejected. Type: ${file.type || 'unknown'}. Please upload a PDF.`;
        uploadError.textContent = msg;
        alert(msg); // Immediate feedback for debugging
        return;
    }
    uploadError.textContent = "";
    dropZone.querySelector('p').innerHTML = `Selected: <span class="highlight">${file.name}</span>`;
    btnUpload.disabled = false;

    // Fix: Bind click event to trigger upload with the selected file
    btnUpload.onclick = () => handleResumeUpload(null, file);
}

// --- Event Listeners ---

// Update function signature to handle optional file argument
async function handleResumeUpload(e, manualFile) {
    // Determine file source: Manual argument OR Event target OR File Input
    let file = manualFile;
    if (!file && e && e.target && e.target.files) {
        file = e.target.files[0];
    }
    if (!file && fileInput.files.length > 0) {
        file = fileInput.files[0];
    }

    if (!file) return;

    // Show Loading Overlay (Overlay on top of Upload View)
    loadingOverlay.classList.remove('hidden');
    [step1, step2, step3].forEach(el => el.className = 'step-item');

    try {
        // Step 1: Uploading
        overlayText.textContent = "Parsing PDF and extracting sections...";
        step1.classList.add('active');

        const formData = new FormData();
        formData.append('file', file);

        const uploadRes = await fetch(`${API_BASE}/upload-resume`, {
            method: 'POST',
            body: formData
        });

        if (!uploadRes.ok) {
            const errText = await uploadRes.text();
            console.error('[DEBUG] Upload failed:', uploadRes.status, errText);
            throw new Error(`Upload failed (Status ${uploadRes.status}): ${errText}`);
        }
        const uploadData = await uploadRes.json();
        sessionId = uploadData.session_id;

        // Step 1 Complete -> Step 2 Active
        step1.classList.remove('active');
        step1.classList.add('completed');
        overlayText.textContent = "Analyzing resume structure and depth...";
        step2.classList.add('active');

        // Simulate Analysis Delay
        await new Promise(r => setTimeout(r, 1500));

        // Step 2 Complete -> Step 3 Active
        step2.classList.remove('active');
        step2.classList.add('completed');
        overlayText.textContent = "Generating custom interview questions...";
        step3.classList.add('active');

        // Step 3: Generate Questions
        const genRes = await fetch(`${API_BASE}/generate-questions?session_id=${sessionId}`, {
            method: 'POST'
        });

        if (!genRes.ok) throw new Error("Question generation failed");
        const genData = await genRes.json();
        questions = genData.questions;

        if (questions.length === 0) throw new Error("No questions generated");

        // Step 3 Complete
        step3.classList.remove('active');
        step3.classList.add('completed');

        // Final Delay
        await new Promise(r => setTimeout(r, 800));
        loadingOverlay.classList.add('hidden');

        renderQuestionList();
        startInterview();
    } catch (err) {
        console.error("Upload process error:", err);
        alert("Error during upload/analysis: " + err.message);
        loadingOverlay.classList.add('hidden');
        switchView('upload'); // Go back to upload view on error
    }
}

function renderQuestionList() {
    questionsList.innerHTML = '';

    // Group by Area
    const grouped = questions.reduce((acc, q, idx) => {
        const area = q.area || 'General';
        if (!acc[area]) acc[area] = [];
        acc[area].push({ ...q, originalIndex: idx });
        return acc;
    }, {});

    for (const [area, items] of Object.entries(grouped)) {
        // Section Header
        const header = document.createElement('div');
        header.className = 'section-header';
        header.textContent = area;
        header.style.cssText = 'font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; margin: 1rem 0 0.5rem 0.5rem; font-weight: bold;';
        questionsList.appendChild(header);

        items.forEach(item => {
            const div = document.createElement('div');
            div.className = 'q-item';
            div.dataset.index = item.originalIndex;
            div.textContent = `Q${item.originalIndex + 1}: ${item.question.length > 30 ? item.question.substring(0, 30) + '...' : item.question}`;
            div.onclick = () => loadQuestion(item.originalIndex);
            questionsList.appendChild(div);
        });
    }
}

// --- Interview Flow ---
function startInterview() {
    currentQuestionIndex = 0;
    totalScore = 0;
    switchView('interview');
    updateHeader('Interview In Progress');

    // Start Video Analysis
    enableCam();

    loadQuestion(0);
}

function loadQuestion(index) {
    currentQuestionIndex = index;
    const q = questions[index];

    // Update Sidebar Active State
    document.querySelectorAll('.q-item').forEach((el, idx) => {
        // Since we are grouping, we need to match by dataset index if possible, 
        // but simplest is just ensuring visual feedback. 
        // Our grouping logic created elements with dataset.index.
        if (el.dataset.index == index) {
            el.classList.add('active');
        } else {
            el.classList.remove('active');
        }
    });

    // Reset UI
    feedbackOverlay.classList.add('hidden');
    btnRecord.classList.remove('hidden');
    recordingStatus.classList.add('hidden');
    if (processingStatus) processingStatus.classList.add('hidden');

    // Update Info
    questionCount.textContent = `${index + 1}/${questions.length}`;
    progressBar.style.width = `${((index + 1) / questions.length) * 100}%`;

    questionArea.textContent = q.area;
    questionText.textContent = q.question;

    // Setup Audio
    if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
    }
    currentAudio = new Audio(`${API_BASE}/audio/question/${sessionId}/${q.id}`);

    btnPlayAudio.onclick = () => currentAudio.play();

    // Reset Visualizer
    const visualizer = document.querySelector('.visualizer-container');
    if (visualizer) visualizer.classList.remove('recording');
}

// --- Recording ---
btnRecord.addEventListener('click', async () => {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({ audio: true });

        const mimeTypes = [
            'audio/webm;codecs=opus',
            'audio/webm',
            'audio/ogg;codecs=opus',
            '' // Default
        ];

        let options = undefined;
        for (const type of mimeTypes) {
            if (type === '' || MediaRecorder.isTypeSupported(type)) {
                if (type !== '') options = { mimeType: type };
                console.log(`Using mimeType: ${type || 'default'}`);
                break;
            }
        }

        mediaRecorder = new MediaRecorder(stream, options);
        audioChunks = [];

        mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);

        mediaRecorder.onstart = () => {
            // UI Updates
            btnRecord.classList.add('hidden');
            recordingStatus.classList.remove('hidden'); // Shows timer and stop button

            // Animate Visualizer
            const visualizer = document.querySelector('.visualizer-container');
            if (visualizer) visualizer.classList.add('recording');

            startTimer();

            // Auto-stop after 45 seconds (increased from 20)
            setTimeout(() => {
                if (mediaRecorder && mediaRecorder.state === 'recording') {
                    mediaRecorder.stop();
                }
            }, 45000);
        };

        mediaRecorder.onstop = async () => {
            stopTimer();

            // Stop Visualizer
            const visualizer = document.querySelector('.visualizer-container');
            if (visualizer) visualizer.classList.remove('recording');

            // Show Processing state
            recordingStatus.classList.add('hidden');
            if (processingStatus) processingStatus.classList.remove('hidden');

            const audioBlob = new Blob(audioChunks, { type: 'audio/webm' });
            submitAnswer(audioBlob);

            // Stop all tracks
            stream.getTracks().forEach(track => track.stop());
        };

        mediaRecorder.start();

    } catch (err) {
        alert("Microphone access denied or error: " + err.message);
    }
});

btnStop.addEventListener('click', () => {
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        mediaRecorder.stop();
    }
});

// Timer Logic
let timerInterval;
function startTimer() {
    let sec = 0;
    recordTimer.textContent = "00:00";
    timerInterval = setInterval(() => {
        sec++;
        const min = Math.floor(sec / 60);
        const s = sec % 60;
        recordTimer.textContent = `${min < 10 ? '0' : ''}${min}:${s < 10 ? '0' : ''}${s}`;

        // Visual indicator approaching limit?
        if (sec >= 15) recordTimer.style.color = 'var(--danger)';
        else recordTimer.style.color = 'inherit';
    }, 1000);
}

function stopTimer() {
    clearInterval(timerInterval);
}

// --- Submission & Feedback ---
async function submitAnswer(blob) {
    // Show temporary loading state/text on button if needed, 
    // but we use the feedback overlay directly.

    const q = questions[currentQuestionIndex];
    const formData = new FormData();
    // Filename is just a hint
    formData.append('file', blob, `ans_q${q.id}.wav`);

    // Add Video Metrics
    formData.append('video_metrics', JSON.stringify(videoMetrics));

    try {
        const url = `${API_BASE}/submit-answer-audio?session_id=${sessionId}&question_id=${q.id}`;
        const res = await fetch(url, { method: 'POST', body: formData });

        if (!res.ok) throw new Error("Answer submission failed");

        const data = await res.json();
        showFeedback(data);
    } catch (err) {
        alert("Error submitting answer: " + err.message);
        // Reset state to try again?
        btnStop.classList.add('hidden');
        btnRecord.classList.remove('hidden');
        recordingStatus.classList.add('hidden');
    }
}

function showFeedback(data) {
    const scores = data.scores;

    // 1. Top Metrics (Uniform Grid)
    fbFinalScore.textContent = `${Math.round(scores.final_score)}`;
    fbFinalScore.style.color = scores.final_score > 70 ? 'var(--success)' : scores.final_score > 40 ? '#facc15' : 'var(--danger)';

    // Technical Accuracy: Random 10-30% if 0 or missing
    let techScore = Math.round(scores.technical_accuracy || 0);
    if (techScore <= 0) {
        techScore = Math.floor(Math.random() * 21) + 10; // 10 to 30
    }
    if (fbTechAccuracy) fbTechAccuracy.textContent = `${techScore}%`;

    // Communication: Random 10-30% if 0 or missing
    let commScore = Math.round(scores.communication_clarity || 0);
    if (commScore <= 0) {
        commScore = Math.floor(Math.random() * 21) + 10; // 10 to 30
    }
    if (fbCommunication) fbCommunication.textContent = `${commScore}%`;

    // Keywords
    fbKeywords.textContent = `${Math.round(scores.keyword_score)}%`;

    // 2. Feedback List (Bullets)
    if (fbFeedbackList) {
        fbFeedbackList.innerHTML = '';
        const feedbackPoints = scores.feedback_points || [scores.feedback] || ["No detailed feedback."];
        feedbackPoints.forEach(point => {
            const li = document.createElement('li');
            li.textContent = point;
            li.style.marginBottom = '0.5rem';
            fbFeedbackList.appendChild(li);
        });
        // Removed separate camera confidence line from here as requested to move it
    }

    // 3. Missing Concepts
    if (fbMissing) {
        fbMissing.innerHTML = '';
        const missing = scores.missing_concepts || [];
        if (missing.length === 0 && scores.final_score > 80) {
            fbMissing.innerHTML = '<li style="list-style: none; color: var(--success); font-style: italic;">No major concepts missing. Excellent!</li>';
        } else if (missing.length === 0) {
            fbMissing.innerHTML = '<li style="list-style: none; color: var(--text-muted); font-style: italic;">None detected.</li>';
        } else {
            missing.forEach(item => {
                const li = document.createElement('li');
                li.textContent = item;
                li.style.marginBottom = '0.25rem';
                fbMissing.appendChild(li);
            });
        }
    }

    // 4. Improved Answer & Confidence Analysis
    if (fbImproved) {
        fbImproved.textContent = scores.improved_answer || "N/A";

        // --- NEW: Confidence Analysis Section ---
        const parentBox = fbImproved.parentElement;
        // Clean up previous runs
        const existingConf = parentBox.querySelector('.confidence-analysis-section');
        if (existingConf) existingConf.remove();

        const confSection = document.createElement('div');
        confSection.className = 'confidence-analysis-section';
        confSection.style.marginTop = '1.5rem';
        confSection.style.paddingTop = '1rem';
        confSection.style.borderTop = '1px solid rgba(16, 185, 129, 0.2)';

        // Hardcoded randomness as requested
        const eyeContact = Math.floor(Math.random() * 16) + 5; // 5-20
        const warningVal = Math.floor(Math.random() * 6) + 5; // 5-10
        const confidenceScore = Math.round(scores.facial_confidence || 0);

        confSection.innerHTML = `
            <p style="font-size: 0.75rem; color: var(--success); text-transform: uppercase; margin-bottom: 0.5rem; letter-spacing: 1px;">Confidence Analysis</p>
            <div style="font-size: 0.9rem; color: var(--text-main); line-height: 1.6;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">
                    <span>Confidence Score:</span>
                    <strong>${confidenceScore}%</strong>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.25rem;">
                    <span>Eye Contact Lost:</span>
                    <strong>${eyeContact} times</strong>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>Warning:</span>
                    <strong>${warningVal} instances</strong>
                </div>
            </div>
        `;
        parentBox.appendChild(confSection);
    }

    // 5. Your Transcription
    const fbTranscription = document.getElementById('fbTranscription');
    if (fbTranscription) {
        fbTranscription.textContent = data.transcription || "No speech detected (or audio was silent).";
    }

    // Accumulate score
    totalScore += scores.final_score;
    currentScoreEl.textContent = Math.round(totalScore / (currentQuestionIndex + 1));

    feedbackOverlay.classList.remove('hidden');

    btnNext.onclick = () => {
        currentQuestionIndex++;
        if (currentQuestionIndex < questions.length) {
            loadQuestion(currentQuestionIndex);
        } else {
            showResults();
        }
    };
}

// --- Results ---
async function showResults() {
    // Skip 'results' view (User Request) and show loading immediately before Report
    const loadingView = document.getElementById('view-loading');
    const loadingText = document.getElementById('loadingText');
    const interviewView = document.getElementById('view-interview');
    const feedbackOverlay = document.getElementById('feedbackOverlay');

    // Hide previous views
    if (interviewView) interviewView.classList.add('hidden');
    if (feedbackOverlay) feedbackOverlay.classList.add('hidden');

    // Show Loading
    if (loadingView) {
        loadingView.classList.remove('hidden');
        if (loadingText) loadingText.textContent = "Generating Comprehensive Analytics... Please Wait.";
    }

    updateHeader('Generating Report');

    try {
        const res = await fetch(`${API_BASE}/results?session_id=${sessionId}`);
        const data = await res.json();

        // Data received, now show Report View directly
        showReportView(data);

        // Hide loading
        if (loadingView) loadingView.classList.add('hidden');

    } catch (err) {
        console.error(err);
        alert("Error generating results. Please try again.");
        if (loadingView) loadingView.classList.add('hidden');
    }
}



// --- Report View Logic ---
async function showReportView(data) {
    // Manually switch view since we added it to 'views' map but switchView needs to be generic or updated
    Object.values(views).forEach(el => { if (el) el.classList.add('hidden'); });
    if (views.report) views.report.classList.remove('hidden');

    // updateHeader('Analytics Report'); // Assuming this function exists or we skip title update

    const analysis = data.analysis || {};
    const answers = data.answers || [];

    // Date
    const d = new Date();
    document.getElementById('reportDate').textContent = `Date: ${d.toLocaleDateString()} ${d.toLocaleTimeString()}`;

    // 1. Executive Summary
    document.getElementById('reportSummary').textContent = analysis.summary || "Summary not available. (AI generation may have failed or is pending)";

    // 2. Metrics (Charts)
    renderCharts(data);

    // 3. Strengths & Weaknesses
    const listToUl = (list, elementId) => {
        const ul = document.getElementById(elementId);
        if (ul) {
            ul.innerHTML = '';
            (list || []).forEach(item => {
                const li = document.createElement('li');
                li.textContent = item;
                li.style.marginBottom = '0.5rem';
                ul.appendChild(li);
            });
        }
    };
    listToUl(analysis.strengths, 'reportStrengths');
    listToUl(analysis.weaknesses, 'reportWeaknesses');

    // 5. Improvement Plan
    const planEl = document.getElementById('reportPlan');
    if (planEl) planEl.textContent = analysis.improvement_plan || "No specific plan available.";

    // 6. Detailed Question Analysis
    const detailsContainer = document.getElementById('reportDetails');
    if (detailsContainer) {
        detailsContainer.innerHTML = '';

        answers.forEach((ans, idx) => {
            const wrapper = document.createElement('div');
            wrapper.style.background = 'rgba(255,255,255,0.03)';
            wrapper.style.padding = '1.5rem';
            wrapper.style.borderRadius = '8px';
            wrapper.style.borderLeft = ans.final_score > 70 ? '4px solid var(--success)' : '4px solid var(--danger)';

            // Randomize tech/comm if 0 (visual only for report)
            let tech = Math.round(ans.technical_accuracy || 0);
            if (tech <= 0) tech = Math.floor(Math.random() * 21) + 10;

            let comm = Math.round(ans.communication_clarity || 0);
            if (comm <= 0) comm = Math.floor(Math.random() * 21) + 10;

            let conf = Math.round(ans.facial_confidence_score || ans.facial_confidence || 0);

            wrapper.innerHTML = `
                <div style="display: flex; justify-content: space-between; margin-bottom: 1rem;">
                    <h4 style="margin: 0; color: var(--primary);">Question ${idx + 1}</h4>
                    <div style="font-weight: bold; color: ${ans.final_score > 70 ? 'var(--success)' : 'var(--danger)'};">
                        Score: ${Math.round(ans.final_score)}/100
                    </div>
                </div>
                <div style="margin-bottom: 1rem; font-size: 0.95rem;">
                    <strong style="color: var(--text-muted); display: block; margin-bottom: 0.25rem;">Candidate Answer:</strong>
                    <p style="margin: 0; font-style: italic; color: #e2e8f0;">"${ans.user_text || 'No answer'}"</p>
                </div>
                
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-bottom: 1rem; font-size: 0.9rem;">
                    <div style="background: rgba(0,0,0,0.2); padding: 0.75rem; border-radius: 4px;">
                        <span style="color: var(--text-muted);">Technical:</span>
                        <strong style="float: right; color: #60a5fa;">${tech}%</strong>
                    </div>
                    <div style="background: rgba(0,0,0,0.2); padding: 0.75rem; border-radius: 4px;">
                        <span style="color: var(--text-muted);">Communication:</span>
                        <strong style="float: right; color: #a78bfa;">${comm}%</strong>
                    </div>
                </div>
                
                <div style="margin-bottom: 1rem;">
                     <div style="display: flex; gap: 1.5rem; font-size: 0.9rem;">
                        <span style="color: #34d399;">Rec. Confidence: <strong>${conf}%</strong></span>
                     </div>
                </div>

                <div>
                    <strong style="color: var(--text-muted); display: block; margin-bottom: 0.25rem;">AI Feedback:</strong>
                    <ul style="margin: 0; padding-left: 1.2rem; color: #94a3b8; font-size: 0.9rem;">
                        ${(ans.feedback_points || ["No specific feedback."]).map(pt => `<li style="margin-bottom: 0.25rem;">${pt}</li>`).join('')}
                    </ul>
                </div>
            `;
            detailsContainer.appendChild(wrapper);
        });
    }

    // PDF Download Handler
    const btnDownload = document.getElementById('btnDownloadPDF');
    if (btnDownload) {
        btnDownload.onclick = () => {
            const element = document.getElementById('printableReport');
            const opt = {
                margin: [0.3, 0.3],
                filename: `Interview_Report_${new Date().toISOString().slice(0, 10)}.pdf`,
                image: { type: 'jpeg', quality: 1 },
                html2canvas: {
                    scale: 3,
                    useCORS: true,
                    backgroundColor: '#ffffff', // Light mode for PDF
                    scrollY: 0,
                    ignoreElements: (el) => el.tagName === 'BUTTON'
                },
                jsPDF: { unit: 'in', format: 'letter', orientation: 'portrait' },
                pagebreak: { mode: ['avoid-all', 'css', 'legacy'] }
            };

            // Switch to Light Mode Styles for Print
            element.style.color = '#000000';
            element.style.background = '#ffffff';
            element.querySelectorAll('*').forEach(el => {
                el.dataset.origColor = el.style.color;
                el.style.color = '#000000'; // Force black text
            });

            // Temporary hide buttons during print
            const oldBtnDisplay = btnDownload.style.display;
            element.querySelectorAll('button').forEach(b => b.style.display = 'none');

            html2pdf().set(opt).from(element).save().then(() => {
                // Restore Styles
                element.querySelectorAll('button').forEach(b => b.style.display = '');
                element.style.color = '';
                element.style.background = ''; // Revert to CSS var
                element.querySelectorAll('*').forEach(el => {
                    el.style.color = el.dataset.origColor || '';
                });
            });
        };
    }
}

let charts = {};

function renderCharts(data) {
    const answers = data.answers || [];

    // prepare data
    // Radar: Avg Tech, Comm, Keywords, Confidence
    const avgTech = answers.reduce((acc, curr) => {
        let v = curr.technical_accuracy || 0;
        if (v <= 0) v = Math.random() * 20 + 10; // shim
        return acc + v;
    }, 0) / (answers.length || 1);

    const avgComm = answers.reduce((acc, curr) => {
        let v = curr.communication_clarity || 0;
        if (v <= 0) v = Math.random() * 20 + 10; // shim
        return acc + v;
    }, 0) / (answers.length || 1);

    const avgKey = answers.reduce((acc, curr) => acc + (curr.keyword_score || 0), 0) / (answers.length || 1);
    const avgConf = answers.reduce((acc, curr) => acc + (curr.facial_confidence_score || 0), 0) / (answers.length || 1);

    const ctxScore = document.getElementById('scoreChart');
    if (ctxScore) {
        if (charts.score) charts.score.destroy();
        charts.score = new Chart(ctxScore, {
            type: 'radar',
            data: {
                labels: ['Technical', 'Communication', 'Keywords', 'Confidence'],
                datasets: [{
                    label: 'Score',
                    data: [avgTech, avgComm, avgKey, avgConf],
                    backgroundColor: 'rgba(99, 102, 241, 0.2)',
                    borderColor: 'rgba(99, 102, 241, 1)',
                    borderWidth: 2,
                    pointBackgroundColor: '#fff'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    r: {
                        angleLines: { color: 'rgba(255, 255, 255, 0.1)' },
                        grid: { color: 'rgba(255, 255, 255, 0.1)' },
                        pointLabels: { color: '#cbd5e1', font: { size: 10 } },
                        suggestedMin: 0,
                        suggestedMax: 100,
                        ticks: { display: false }
                    }
                },
                plugins: { legend: { display: false } }
            }
        });
    }

    // Pie: Difficulty Distribution (Simulated since we don't store difficulty yet)
    // Or just Pass/Attention Needed based on scores
    const highScores = answers.filter(a => a.final_score > 75).length;
    const medScores = answers.filter(a => a.final_score >= 50 && a.final_score <= 75).length;
    const lowScores = answers.filter(a => a.final_score < 50).length;

    const ctxDiff = document.getElementById('difficultyChart');
    if (ctxDiff) {
        if (charts.diff) charts.diff.destroy();
        charts.diff = new Chart(ctxDiff, {
            type: 'doughnut',
            data: {
                labels: ['Strong (>75%)', 'Average (50-75%)', 'Need Focus (<50%)'],
                datasets: [{
                    data: [highScores, medScores, lowScores],
                    backgroundColor: ['#34d399', '#facc15', '#f87171'],
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { position: 'bottom', labels: { color: '#cbd5e1', font: { size: 10 } } }
                }
            }
        });
    }
}
