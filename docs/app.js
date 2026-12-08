/* ===================================================================
   RSL Recognizer — app.js
   Video → MediaPipe Hands → ONNX Classifier → Gloss
   + Skeleton overlay visualization
   =================================================================== */

// --- Global State ---
let onnxSession = null;
let meta = null;       // { id2label, norm_mean, norm_std, seq_length, n_features }
let mpHands = null;
let webcamStream = null;
let isRecording = false;
let recordedFrames = [];
let recordedFrames2h = []; // 2-hand landmarks for annotation (126 features)
let recordTimer = null;

// Resolver for MediaPipe callback — set once, resolved per-frame
let mpResolve = null;
let isProcessing = false;
let webcamSkeletonId = null; // requestAnimationFrame ID for live skeleton

// --- Annotation dataset accumulator ---
let annotationDataset = []; // array of { label, slovo, frames: [[126 floats], ...] }

// Skeleton playback state
let skeletonPlaying = false;
let skeletonAnimId = null;

const MODEL_PATH  = 'model/gesture_classifier.onnx';
const META_PATH   = 'model/model_meta.json';
const SEQ_LENGTH  = 64;
const N_FEATURES  = 126;
const TOP_K       = 5;

// MediaPipe Hands connections (pairs of landmark indices)
const HAND_CONNECTIONS = [
    [0,1],[1,2],[2,3],[3,4],       // thumb
    [0,5],[5,6],[6,7],[7,8],       // index
    [0,9],[9,10],[10,11],[11,12],   // middle
    [0,13],[13,14],[14,15],[15,16], // ring
    [0,17],[17,18],[18,19],[19,20], // pinky
    [5,9],[9,13],[13,17],          // palm cross-connections
];

// Colors for finger groups
const FINGER_COLORS = {
    thumb:  '#FF4444',
    index:  '#FF8800',
    middle: '#FFDD00',
    ring:   '#44DD44',
    pinky:  '#4488FF',
    palm:   '#CCCCCC',
};

function getConnectionColor(i0, i1) {
    if ([0,1,2,3,4].includes(i0) && [0,1,2,3,4].includes(i1)) return FINGER_COLORS.thumb;
    if ([5,6,7,8].includes(i0) && [5,6,7,8].includes(i1)) return FINGER_COLORS.index;
    if ((i0 === 0 && i1 === 5) || (i0 === 5 && i1 === 0)) return FINGER_COLORS.index;
    if ([9,10,11,12].includes(i0) && [9,10,11,12].includes(i1)) return FINGER_COLORS.middle;
    if ((i0 === 0 && i1 === 9) || (i0 === 9 && i1 === 0)) return FINGER_COLORS.middle;
    if ([13,14,15,16].includes(i0) && [13,14,15,16].includes(i1)) return FINGER_COLORS.ring;
    if ((i0 === 0 && i1 === 13) || (i0 === 13 && i1 === 0)) return FINGER_COLORS.ring;
    if ([17,18,19,20].includes(i0) && [17,18,19,20].includes(i1)) return FINGER_COLORS.pinky;
    if ((i0 === 0 && i1 === 17) || (i0 === 17 && i1 === 0)) return FINGER_COLORS.pinky;
    return FINGER_COLORS.palm;
}

// --- Init ---
window.addEventListener('DOMContentLoaded', init);

async function init() {
    showLoading('Загрузка метаданных модели...');
    try {
        // 1. Load metadata
        const resp = await fetch(META_PATH);
        if (!resp.ok) throw new Error('Не удалось загрузить model_meta.json');
        const raw = await resp.json();
        meta = {
            id2label:  raw.id2label || {},
            norm_mean: new Float32Array(raw.norm_mean || []),
            norm_std:  new Float32Array(raw.norm_std  || []),
            seq_length: raw.seq_length || SEQ_LENGTH,
            n_features: raw.n_features || N_FEATURES,
        };
        // Fix std zeros
        for (let i = 0; i < meta.norm_std.length; i++) {
            if (meta.norm_std[i] < 1e-6) meta.norm_std[i] = 1.0;
        }
        console.log('[RSL] Metadata loaded:', meta.n_features, 'features,', Object.keys(meta.id2label).length, 'classes');

        // 2. Load ONNX model
        showLoading('Загрузка ONNX модели (14 МБ)...');
        onnxSession = await ort.InferenceSession.create(MODEL_PATH, {
            executionProviders: ['wasm'],
        });
        console.log('[RSL] ONNX session created, inputs:', onnxSession.inputNames, 'outputs:', onnxSession.outputNames);

        // 3. Init MediaPipe Hands
        showLoading('Инициализация MediaPipe Hands...');
        mpHands = new Hands({
            locateFile: (file) =>
                `https://cdn.jsdelivr.net/npm/@mediapipe/hands@0.4.1675469240/${file}`,
        });
        mpHands.setOptions({
            maxNumHands: 2,
            modelComplexity: 1,
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5,
        });

        // Set onResults ONCE — it resolves the current mpResolve promise
        // Returns flat (1 hand, for skeleton drawing), flat2hands (both hands, 126 floats — used for classifier),
        // and landmarks for all hands (for drawing)
        mpHands.onResults((results) => {
            if (mpResolve) {
                const resolve = mpResolve;
                mpResolve = null;
                if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
                    // First hand — for current classifier (63 features)
                    const hand = results.multiHandLandmarks[0];
                    const flat = [];
                    for (const lm of hand) {
                        flat.push(lm.x, lm.y, lm.z);
                    }

                    // Both hands — Left at [0..62], Right at [63..125], matching training layout
                    // Videos in Slovo and webcam are mirrored: Left hand has higher x, Right has lower x
                    const flat2hands = new Array(126).fill(0);
                    const nHands = Math.min(results.multiHandLandmarks.length, 2);
                    if (nHands === 2) {
                        // Two hands: determine Left/Right by average x-coordinate (more stable than multiHandedness)
                        const avgX = [];
                        for (let h = 0; h < 2; h++) {
                            let sx = 0;
                            for (let j = 0; j < results.multiHandLandmarks[h].length; j++) {
                                sx += results.multiHandLandmarks[h][j].x;
                            }
                            avgX.push(sx / results.multiHandLandmarks[h].length);
                        }
                        // Mirrored video: higher avgX = Left hand (offset 0), lower avgX = Right hand (offset 63)
                        const leftIdx = avgX[0] >= avgX[1] ? 0 : 1;
                        const rightIdx = 1 - leftIdx;
                        for (let j = 0; j < results.multiHandLandmarks[leftIdx].length; j++) {
                            flat2hands[0 + j * 3 + 0] = results.multiHandLandmarks[leftIdx][j].x;
                            flat2hands[0 + j * 3 + 1] = results.multiHandLandmarks[leftIdx][j].y;
                            flat2hands[0 + j * 3 + 2] = results.multiHandLandmarks[leftIdx][j].z;
                        }
                        for (let j = 0; j < results.multiHandLandmarks[rightIdx].length; j++) {
                            flat2hands[63 + j * 3 + 0] = results.multiHandLandmarks[rightIdx][j].x;
                            flat2hands[63 + j * 3 + 1] = results.multiHandLandmarks[rightIdx][j].y;
                            flat2hands[63 + j * 3 + 2] = results.multiHandLandmarks[rightIdx][j].z;
                        }
                    } else if (nHands === 1) {
                        // One hand: use multiHandedness label, fallback to offset 0 (Left)
                        let offset = 0;
                        try {
                            if (results.multiHandedness && results.multiHandedness[0]) {
                                const cls = results.multiHandedness[0];
                                const lbl = Array.isArray(cls) ? (cls[0].label || cls[0].categoryName) : (cls.label || cls.categoryName);
                                if (lbl === 'Right') offset = 63;
                            }
                        } catch(e) { /* fallback: Left */ }
                        for (let j = 0; j < results.multiHandLandmarks[0].length; j++) {
                            flat2hands[offset + j * 3 + 0] = results.multiHandLandmarks[0][j].x;
                            flat2hands[offset + j * 3 + 1] = results.multiHandLandmarks[0][j].y;
                            flat2hands[offset + j * 3 + 2] = results.multiHandLandmarks[0][j].z;
                        }
                    }

                    // НЕ центрируем покадрово — сырые координаты.
                    // Центрирование (x, y) по якорю первого кадра делается
                    // один раз на весь батч в preprocessLandmarks(), чтобы
                    // сохранить траектории движения рук (И ≠ Й).

                    resolve({
                        flat,
                        flat2hands,
                        landmarks: hand,
                        allHandLandmarks: results.multiHandLandmarks,
                    });
                } else {
                    resolve(null);
                }
            }
        });

        // Initialize MediaPipe — this loads the WASM/WebGL model
        await mpHands.initialize();
        console.log('[RSL] MediaPipe Hands initialized');

        hideLoading();
        setupDragDrop();
        setupFileInput();
    } catch (err) {
        document.getElementById('loadingText').textContent =
            'Ошибка загрузки: ' + err.message;
        console.error('[RSL] Init error:', err);
    }
}

// --- UI Helpers ---
function showLoading(text) {
    const el = document.getElementById('loadingOverlay');
    el.classList.remove('hidden');
    document.getElementById('loadingText').textContent = text;
}
function hideLoading() {
    document.getElementById('loadingOverlay').classList.add('hidden');
}

function switchMode(mode) {
    document.querySelectorAll('.mode-tab').forEach(t => t.classList.remove('active'));
    document.querySelector(`.mode-tab[data-mode="${mode}"]`).classList.add('active');

    document.getElementById('uploadPanel').style.display = mode === 'upload' ? 'block' : 'none';
    document.getElementById('webcamPanel').style.display = mode === 'webcam' ? 'block' : 'none';

    if (mode === 'webcam') {
        // Hide video preview and results when switching to webcam
        document.getElementById('previewPanel').style.display = 'none';
        document.getElementById('progressPanel').style.display = 'none';
        document.getElementById('resultsPanel').style.display = 'none';
        stopSkeletonPlayback();
    }
    if (mode === 'upload') {
        stopWebcam();
        // Hide webcam result overlay
        const wo = document.getElementById('webcamResultOverlay');
        if (wo) wo.classList.remove('visible');
    }
}

function resetUI() {
    document.getElementById('previewPanel').style.display = 'none';
    document.getElementById('progressPanel').style.display = 'none';
    document.getElementById('resultsPanel').style.display = 'none';
    document.getElementById('uploadPanel').style.display = 'block';
    stopSkeletonPlayback();
    const vid = document.getElementById('previewVideo');
    vid.pause();
    vid.removeAttribute('src');
    vid.load();
    clearOverlay();
}

function setProgress(pct, text) {
    document.getElementById('progressBar').style.width = pct + '%';
    document.getElementById('progressText').textContent = text;
}

// --- Drag & Drop ---
function setupDragDrop() {
    const area = document.getElementById('uploadArea');
    ['dragenter', 'dragover'].forEach(e =>
        area.addEventListener(e, ev => { ev.preventDefault(); area.classList.add('dragover'); }));
    ['dragleave', 'drop'].forEach(e =>
        area.addEventListener(e, ev => { ev.preventDefault(); area.classList.remove('dragover'); }));
    area.addEventListener('drop', ev => {
        const file = ev.dataTransfer.files[0];
        if (file && file.type.startsWith('video/')) loadVideoFile(file);
    });
}

function setupFileInput() {
    document.getElementById('fileInput').addEventListener('change', ev => {
        const file = ev.target.files[0];
        if (file) loadVideoFile(file);
    });
}

function loadVideoFile(file) {
    const url = URL.createObjectURL(file);
    const vid = document.getElementById('previewVideo');
    vid.src = url;
    document.getElementById('uploadPanel').style.display = 'none';
    document.getElementById('previewPanel').style.display = '';
    document.getElementById('resultsPanel').style.display = 'none';
    document.getElementById('progressPanel').style.display = 'none';
    stopSkeletonPlayback();
    clearOverlay();
    // Reset skeleton button
    const btnSkeleton = document.getElementById('btnSkeleton');
    if (btnSkeleton) {
        btnSkeleton.textContent = 'Показать скелет';
        btnSkeleton.disabled = false;
    }
}

// --- Webcam ---
async function startWebcam() {
    try {
        webcamStream = await navigator.mediaDevices.getUserMedia({
            video: { width: 640, height: 480, facingMode: 'user' },
        });
        const vid = document.getElementById('webcamVideo');
        vid.srcObject = webcamStream;
        document.getElementById('btnStartCam').style.display = 'none';
        document.getElementById('btnStopCam').style.display = '';
        document.getElementById('btnRecord').disabled = false;
        document.getElementById('btnRecordPhrase').disabled = false;
        startLiveSkeleton();
    } catch (err) {
        alert('Не удалось включить камеру: ' + err.message);
    }
}

/**
 * Live skeleton overlay — draws hand landmarks on webcam feed in real time.
 * Runs at ~12fps to avoid overloading MediaPipe while camera is on.
 */
function startLiveSkeleton() {
    stopLiveSkeleton();
    const vid = document.getElementById('webcamVideo');
    const overlayEl = document.getElementById('webcamOverlay');
    if (!vid || !overlayEl) return;

    const tmpCanvas = document.createElement('canvas');
    const tmpCtx = tmpCanvas.getContext('2d');
    let lastTime = 0;
    const minInterval = 1000 / 12; // ~12 fps
    let busy = false; // guard against overlapping MediaPipe sends

    async function loop(timestamp) {
        if (!webcamStream) return; // camera stopped
        webcamSkeletonId = requestAnimationFrame(loop);

        if (timestamp - lastTime < minInterval) return;
        if (isRecording) return; // recording loop draws its own skeleton
        if (busy) return; // previous extraction still running
        lastTime = timestamp;

        const w = vid.videoWidth || 640;
        const h = vid.videoHeight || 480;
        tmpCanvas.width = w;
        tmpCanvas.height = h;
        tmpCtx.drawImage(vid, 0, 0, w, h);

        busy = true;
        try {
            const result = await extractLandmarksFromCanvas(tmpCanvas);
            if (result && result.allHandLandmarks) {
                drawAllHandSkeletons(overlayEl, result.allHandLandmarks, w, h);
            } else {
                const octx = overlayEl.getContext('2d');
                overlayEl.width = w;
                overlayEl.height = h;
                octx.clearRect(0, 0, w, h);
            }
        } catch (e) {
            console.warn('[RSL] Live skeleton error:', e);
        }
        busy = false;
    }
    webcamSkeletonId = requestAnimationFrame(loop);
    console.log('[RSL] Live skeleton started');
}

function stopLiveSkeleton() {
    if (webcamSkeletonId) {
        cancelAnimationFrame(webcamSkeletonId);
        webcamSkeletonId = null;
    }
    const overlayEl = document.getElementById('webcamOverlay');
    if (overlayEl) {
        const ctx = overlayEl.getContext('2d');
        ctx.clearRect(0, 0, overlayEl.width, overlayEl.height);
    }
}

function stopWebcam() {
    stopLiveSkeleton();
    if (webcamStream) {
        webcamStream.getTracks().forEach(t => t.stop());
        webcamStream = null;
    }
    const vid = document.getElementById('webcamVideo');
    vid.srcObject = null;
    document.getElementById('btnStartCam').style.display = '';
    document.getElementById('btnStopCam').style.display = 'none';
    document.getElementById('btnRecord').disabled = true;
    document.getElementById('btnRecordPhrase').disabled = true;
    isRecording = false;
}

/**
 * Generic webcam recording function.
 * @param {number} durationSec - how many seconds to record
 * @param {string} mode - 'gesture' (single) or 'phrase' (sliding window)
 */
function recordWebcam(durationSec, mode) {
    if (isRecording) return;
    isRecording = true;
    recordedFrames = [];
    recordedFrames2h = [];

    const btnGesture = document.getElementById('btnRecord');
    const btnPhrase = document.getElementById('btnRecordPhrase');
    const activeBtn = mode === 'phrase' ? btnPhrase : btnGesture;

    btnGesture.disabled = true;
    btnPhrase.disabled = true;
    activeBtn.textContent = `Запись... ${durationSec}с`;

    const vid = document.getElementById('webcamVideo');
    const canvas = document.createElement('canvas');
    canvas.width = vid.videoWidth || 640;
    canvas.height = vid.videoHeight || 480;
    const ctx = canvas.getContext('2d');

    const fps = 15;
    let count = 0;
    const maxFrames = fps * durationSec;
    let remaining = durationSec;

    // Countdown timer
    const countdownInterval = setInterval(() => {
        remaining--;
        if (remaining > 0) {
            activeBtn.textContent = `Запись... ${remaining}с`;
        }
    }, 1000);

    const captureInterval = setInterval(async () => {
        if (count >= maxFrames || !isRecording) {
            clearInterval(captureInterval);
            clearInterval(countdownInterval);
            isRecording = false;
            btnGesture.textContent = 'Жест (2 сек)';
            btnPhrase.textContent = 'Фраза (5 сек)';
            btnGesture.disabled = false;
            btnPhrase.disabled = false;

            // Enable annotation button after recording
            const btnAnnotate = document.getElementById('btnExportWebcam');
            if (btnAnnotate && recordedFrames.length > 0) btnAnnotate.disabled = false;

            if (recordedFrames.length > 0) {
                if (mode === 'phrase') {
                    await runPhraseOnFrames(recordedFrames);
                } else {
                    await runPipelineOnFrames(recordedFrames);
                }
            }
            return;
        }
        ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);

        const result = await extractLandmarksFromCanvas(canvas);
        if (result) {
            recordedFrames.push(result.flat2hands);
            // Also store 2-hand data for annotation
            if (!recordedFrames2h) recordedFrames2h = [];
            recordedFrames2h.push(result.flat2hands);
            // Draw live skeleton overlay (both hands)
            const overlayEl = document.getElementById('webcamOverlay');
            if (overlayEl) {
                drawAllHandSkeletons(overlayEl, result.allHandLandmarks, vid.videoWidth || 640, vid.videoHeight || 480);
            }
        } else {
            // Clear skeleton when no hand detected
            const overlayEl = document.getElementById('webcamOverlay');
            if (overlayEl) {
                const octx = overlayEl.getContext('2d');
                octx.clearRect(0, 0, overlayEl.width, overlayEl.height);
            }
        }
        count++;
    }, 1000 / fps);
}

function toggleRecording() {
    recordWebcam(2, 'gesture');
}

function toggleRecordingPhrase() {
    recordWebcam(5, 'phrase');
}

/**
 * Run sliding window sequence pipeline on webcam-recorded frames.
 */
async function runPhraseOnFrames(framesData) {
    document.getElementById('progressPanel').style.display = 'block';
    document.getElementById('resultsPanel').style.display = 'none';

    try {
        const validFrames = framesData.filter(f => f !== null);
        if (validFrames.length === 0) {
            console.log('[RSL] No hand detected in any frame');
            showSequenceResults([], 'Рука не обнаружена');
            showWebcamResult(null);
            return;
        }

        console.log(`[RSL] Webcam phrase: ${validFrames.length} frames with hand`);
        setProgress(50, `Скользящее окно: ${validFrames.length} кадров...`);

        const windows = await slidingWindowClassify(validFrames, (done, total) => {
            const pct = 50 + Math.round((done / total) * 40);
            setProgress(pct, `Классификация: окно ${done}/${total}`);
        });

        const sequence = collapseWithVoting(windows);
        console.log('[RSL] Webcam phrase result:', sequence.map(s => s.label));

        setProgress(100, 'Готово');
        showSequenceResults(sequence, null, windows);

        // Show first gesture on webcam overlay
        if (sequence.length > 0) {
            const text = glossToText(sequence.map(s => s.label));
            const overlay = document.getElementById('webcamResultOverlay');
            if (overlay) {
                overlay.textContent = text;
                overlay.classList.add('visible');
                clearTimeout(overlay._hideTimer);
                overlay._hideTimer = setTimeout(() => overlay.classList.remove('visible'), 8000);
            }
        } else {
            showWebcamResult(null);
        }

    } catch (err) {
        setProgress(0, 'Ошибка: ' + err.message);
        console.error('[RSL] Webcam phrase error:', err);
        showWebcamResult(null);
    }
}

// --- Skeleton Drawing ---

/**
 * Draw hand landmarks and connections on a canvas overlay.
 * @param {HTMLCanvasElement} overlayCanvas - the canvas to draw on
 * @param {Array} landmarks - array of 21 {x, y, z} objects (normalized 0..1)
 * @param {number} videoWidth - actual video pixel width
 * @param {number} videoHeight - actual video pixel height
 */
/**
 * Draw skeleton for one hand on the overlay canvas (does NOT clear canvas).
 */
function drawOneHand(ctx, landmarks, videoWidth, videoHeight, handIndex) {
    if (!landmarks || landmarks.length < 21) return;

    const pts = landmarks.map(lm => ({
        x: lm.x * videoWidth,
        y: lm.y * videoHeight,
    }));

    // Different tint for second hand
    const secondHandTint = handIndex > 0;

    ctx.lineWidth = 3;
    for (const [i0, i1] of HAND_CONNECTIONS) {
        ctx.strokeStyle = secondHandTint ? '#66BBFF' : getConnectionColor(i0, i1);
        ctx.beginPath();
        ctx.moveTo(pts[i0].x, pts[i0].y);
        ctx.lineTo(pts[i1].x, pts[i1].y);
        ctx.stroke();
    }

    for (let i = 0; i < pts.length; i++) {
        const isTip = (i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20);
        const radius = isTip ? 6 : 4;

        ctx.fillStyle = secondHandTint ? '#CCECFF' : '#FFFFFF';
        ctx.strokeStyle = '#000000';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(pts[i].x, pts[i].y, radius, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
    }
}

/**
 * Draw skeleton for one hand (backward-compatible wrapper).
 */
function drawHandSkeleton(overlayCanvas, landmarks, videoWidth, videoHeight) {
    overlayCanvas.width = videoWidth;
    overlayCanvas.height = videoHeight;
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, videoWidth, videoHeight);
    drawOneHand(ctx, landmarks, videoWidth, videoHeight, 0);
}

/**
 * Draw skeletons for all detected hands on the overlay canvas.
 */
function drawAllHandSkeletons(overlayCanvas, allHandLandmarks, videoWidth, videoHeight) {
    overlayCanvas.width = videoWidth;
    overlayCanvas.height = videoHeight;
    const ctx = overlayCanvas.getContext('2d');
    ctx.clearRect(0, 0, videoWidth, videoHeight);
    if (!allHandLandmarks) return;
    for (let h = 0; h < allHandLandmarks.length; h++) {
        drawOneHand(ctx, allHandLandmarks[h], videoWidth, videoHeight, h);
    }

    // --- Рисуем якорь центрирования (перекрестие x, y) ---
    // Якорь = середина между запястьями (2 руки) или запястье (1 рука)
    // Центрирование x+y применяется один раз на весь батч, не покадрово
    const nHands = Math.min(allHandLandmarks.length, 2);
    if (nHands >= 1) {
        let anchorX, anchorY;
        if (nHands >= 2) {
            anchorX = (allHandLandmarks[0][0].x + allHandLandmarks[1][0].x) / 2;
            anchorY = (allHandLandmarks[0][0].y + allHandLandmarks[1][0].y) / 2;
        } else {
            anchorX = allHandLandmarks[0][0].x;
            anchorY = allHandLandmarks[0][0].y;
        }
        const ax = anchorX * videoWidth;
        const ay = anchorY * videoHeight;

        ctx.save();
        ctx.strokeStyle = '#FFD700';
        ctx.lineWidth = 2;
        ctx.setLineDash([8, 6]);
        ctx.globalAlpha = 0.7;

        // Вертикальная пунктирная линия
        ctx.beginPath();
        ctx.moveTo(ax, 0);
        ctx.lineTo(ax, videoHeight);
        ctx.stroke();

        // Горизонтальная пунктирная линия
        ctx.beginPath();
        ctx.moveTo(0, ay);
        ctx.lineTo(videoWidth, ay);
        ctx.stroke();

        // Маркер-ромб в точке якоря (ax, ay)
        const d = 8;
        ctx.setLineDash([]);
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = '#FFD700';
        ctx.beginPath();
        ctx.moveTo(ax, ay - d);
        ctx.lineTo(ax + d, ay);
        ctx.lineTo(ax, ay + d);
        ctx.lineTo(ax - d, ay);
        ctx.closePath();
        ctx.fill();
        ctx.strokeStyle = '#000';
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();
    }
}

function clearOverlay() {
    const overlay = document.getElementById('overlayCanvas');
    if (overlay) {
        const ctx = overlay.getContext('2d');
        ctx.clearRect(0, 0, overlay.width, overlay.height);
    }
}

// --- Skeleton Playback (real-time) ---

async function toggleSkeletonPlayback() {
    if (skeletonPlaying) {
        stopSkeletonPlayback();
        return;
    }

    const videoEl = document.getElementById('previewVideo');
    if (!videoEl.src && !videoEl.currentSrc) return;

    const btn = document.getElementById('btnSkeleton');
    btn.textContent = 'Остановить скелет';
    skeletonPlaying = true;

    const overlay = document.getElementById('overlayCanvas');
    const tmpCanvas = document.createElement('canvas');
    const tmpCtx = tmpCanvas.getContext('2d');

    // Ensure metadata loaded
    if (videoEl.readyState < 1) {
        await new Promise((resolve) => {
            videoEl.onloadedmetadata = resolve;
        });
    }

    // Start video playback from beginning
    videoEl.muted = true;
    videoEl.currentTime = 0;
    await videoEl.play();

    console.log('[RSL] Skeleton playback started');

    // Animation loop: grab frame → MediaPipe → draw skeleton
    async function processFrame() {
        if (!skeletonPlaying || videoEl.paused || videoEl.ended) {
            if (videoEl.ended) {
                stopSkeletonPlayback();
            }
            return;
        }

        tmpCanvas.width = videoEl.videoWidth;
        tmpCanvas.height = videoEl.videoHeight;
        tmpCtx.drawImage(videoEl, 0, 0);

        const result = await extractLandmarksFromCanvas(tmpCanvas);
        if (result && result.allHandLandmarks) {
            drawAllHandSkeletons(overlay, result.allHandLandmarks, videoEl.videoWidth, videoEl.videoHeight);
        } else {
            clearOverlay();
        }

        if (skeletonPlaying) {
            skeletonAnimId = requestAnimationFrame(processFrame);
        }
    }

    skeletonAnimId = requestAnimationFrame(processFrame);
}

function stopSkeletonPlayback() {
    skeletonPlaying = false;
    if (skeletonAnimId) {
        cancelAnimationFrame(skeletonAnimId);
        skeletonAnimId = null;
    }
    const btn = document.getElementById('btnSkeleton');
    if (btn) {
        btn.textContent = 'Показать скелет';
    }
    clearOverlay();
    console.log('[RSL] Skeleton playback stopped');
}

// --- Landmark Extraction ---
function extractLandmarksFromCanvas(canvas) {
    return new Promise((resolve, reject) => {
        mpResolve = resolve;
        mpHands.send({ image: canvas }).catch((err) => {
            console.warn('[RSL] MediaPipe send error:', err);
            mpResolve = null;
            resolve(null);
        });
    });
}

async function extractLandmarksFromVideo(videoEl) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    const frames = [];

    const overlay = document.getElementById('overlayCanvas');

    // Ensure video metadata is loaded
    if (videoEl.readyState < 1) {
        await new Promise((resolve, reject) => {
            videoEl.onloadedmetadata = resolve;
            videoEl.onerror = () => reject(new Error('Ошибка загрузки видео'));
        });
    }

    const duration = videoEl.duration;
    console.log('[RSL] Video duration:', duration, 'readyState:', videoEl.readyState);

    if (!duration || !isFinite(duration)) {
        throw new Error('Не удалось определить длительность видео');
    }

    // Sample up to 90 frames across the video duration
    const maxFrames = 90;
    const step = Math.max(duration / maxFrames, 1 / 30);
    const times = [];
    for (let t = 0; t < duration; t += step) times.push(t);
    if (times.length === 0) times.push(0);

    console.log('[RSL] Will extract', times.length, 'frames, step:', step.toFixed(4), 's');

    let handDetected = 0;

    // Process frames sequentially by seeking
    for (let idx = 0; idx < times.length; idx++) {
        // Seek to the target time
        await seekTo(videoEl, times[idx]);

        // Draw to canvas
        canvas.width = videoEl.videoWidth;
        canvas.height = videoEl.videoHeight;
        ctx.drawImage(videoEl, 0, 0);

        // Extract landmarks via MediaPipe
        const result = await extractLandmarksFromCanvas(canvas);
        if (result) {
            frames.push(result.flat2hands);
            handDetected++;
            // Draw skeleton on overlay during extraction — user sees it (both hands)
            drawAllHandSkeletons(overlay, result.allHandLandmarks, videoEl.videoWidth, videoEl.videoHeight);
        } else {
            frames.push(new Array(N_FEATURES).fill(0));
            clearOverlay();
        }

        const pct = Math.round(((idx + 1) / times.length) * 60);
        setProgress(pct, `Извлечение landmarks: кадр ${idx + 1}/${times.length}`);
    }

    console.log('[RSL] Extraction done:', frames.length, 'frames, hand detected in', handDetected);
    setProgress(60, `Landmarks: ${frames.length} кадров, рука обнаружена в ${handDetected}`);
    return frames;
}

// Helper: seek video to a specific time and wait for it
function seekTo(videoEl, time) {
    return new Promise((resolve) => {
        if (Math.abs(videoEl.currentTime - time) < 0.01) {
            resolve();
            return;
        }
        const handler = () => {
            videoEl.removeEventListener('seeked', handler);
            resolve();
        };
        videoEl.addEventListener('seeked', handler);
        videoEl.currentTime = time;
    });
}

// --- Preprocessing ---
function preprocessLandmarks(framesData) {
    const nf = meta.n_features;
    const sl = meta.seq_length;

    // --- Silent hand detection ---
    // Рука считается "тихой" (фоновой), если mean std по всем 21 точкам < 0.01.
    // Используется только для выбора якоря, landmarks НЕ обнуляются.
    const SILENT_THRESHOLD = 0.01;

    function computeMovement(frames, offset) {
        // Собираем (x, y) для каждой точки по всем кадрам, где рука ненулевая
        const pts = [];
        for (const frame of frames) {
            if (!frame || frame.length < 126) continue;
            const nz = frame.slice(offset, offset + 63).some(v => v !== 0);
            if (!nz) continue;
            const xyArr = [];
            for (let i = 0; i < 21; i++) {
                xyArr.push([frame[offset + i * 3], frame[offset + i * 3 + 1]]);
            }
            pts.push(xyArr);
        }
        if (pts.length < 3) return 0.0;
        // Mean std across all 21 landmarks
        let totalStd = 0;
        for (let i = 0; i < 21; i++) {
            const xs = pts.map(p => p[i][0]);
            const ys = pts.map(p => p[i][1]);
            const stdX = Math.sqrt(xs.reduce((s, v) => s + (v - xs.reduce((a, b) => a + b, 0) / xs.length) ** 2, 0) / xs.length);
            const stdY = Math.sqrt(ys.reduce((s, v) => s + (v - ys.reduce((a, b) => a + b, 0) / ys.length) ** 2, 0) / ys.length);
            totalStd += Math.sqrt(stdX ** 2 + stdY ** 2);
        }
        return totalStd / 21;
    }

    const leftMove = computeMovement(framesData, 0);
    const rightMove = computeMovement(framesData, 63);
    const leftSilent = leftMove > 0 && leftMove < SILENT_THRESHOLD;
    const rightSilent = rightMove > 0 && rightMove < SILENT_THRESHOLD;

    // --- Якорь: первый кадр с max(active hands) ---
    // Active = ненулевая И не silent.
    // Центрирование применяется один раз ко всем кадрам.
    let anchorX = 0, anchorY = 0, anchorFound = false;

    // Находим max количество активных рук
    let maxActive = 0;
    for (const frame of framesData) {
        if (!frame || frame.length < 126) continue;
        const lNz = frame.slice(0, 63).some(v => v !== 0) && !leftSilent;
        const rNz = frame.slice(63, 126).some(v => v !== 0) && !rightSilent;
        const active = (lNz ? 1 : 0) + (rNz ? 1 : 0);
        if (active > maxActive) maxActive = active;
    }

    // Первый кадр с этим количеством — якорь
    if (maxActive > 0) {
        for (const frame of framesData) {
            if (!frame || frame.length < 126) continue;
            const lNz = frame.slice(0, 63).some(v => v !== 0) && !leftSilent;
            const rNz = frame.slice(63, 126).some(v => v !== 0) && !rightSilent;
            const active = (lNz ? 1 : 0) + (rNz ? 1 : 0);
            if (active === maxActive) {
                if (lNz && rNz) {
                    anchorX = (frame[0] + frame[63]) / 2;
                    anchorY = (frame[1] + frame[64]) / 2;
                } else if (lNz) {
                    anchorX = frame[0];
                    anchorY = frame[1];
                } else {
                    anchorX = frame[63];
                    anchorY = frame[64];
                }
                anchorFound = true;
                break;
            }
        }
    }
    // Применяем один и тот же сдвиг ко всем кадрам
    const centered = framesData.map(f => {
        if (!anchorFound || !f) return f;
        const c = [...f];
        for (let i = 0; i < 21; i++) {
            c[0  + i * 3 + 0] -= anchorX;  // Left x
            c[0  + i * 3 + 1] -= anchorY;  // Left y
            c[63 + i * 3 + 0] -= anchorX;  // Right x
            c[63 + i * 3 + 1] -= anchorY;  // Right y
        }
        return c;
    });

    // Pad/truncate each frame to n_features
    const padded = centered.map(f => {
        if (f.length < nf) return [...f, ...new Array(nf - f.length).fill(0)];
        if (f.length > nf) return f.slice(0, nf);
        return [...f];
    });

    // Interpolate to seq_length
    const nFrames = padded.length;
    const result = new Float32Array(sl * nf);

    if (nFrames === 1) {
        for (let t = 0; t < sl; t++)
            for (let j = 0; j < nf; j++)
                result[t * nf + j] = padded[0][j];
    } else {
        for (let j = 0; j < nf; j++) {
            const col = padded.map(f => f[j]);
            for (let t = 0; t < sl; t++) {
                const frac = t / (sl - 1) * (nFrames - 1);
                const lo = Math.floor(frac);
                const hi = Math.min(lo + 1, nFrames - 1);
                const w = frac - lo;
                result[t * nf + j] = col[lo] * (1 - w) + col[hi] * w;
            }
        }
    }

    // Z-score normalization
    for (let t = 0; t < sl; t++) {
        for (let j = 0; j < nf; j++) {
            const idx = t * nf + j;
            result[idx] = (result[idx] - meta.norm_mean[j]) / meta.norm_std[j];
        }
    }

    return result;
}

// --- ONNX Inference ---
async function runInference(inputData) {
    const tensor = new ort.Tensor('float32', inputData, [1, meta.seq_length, meta.n_features]);
    const inputName = onnxSession.inputNames[0];
    const feeds = { [inputName]: tensor };
    const output = await onnxSession.run(feeds);
    const outputName = onnxSession.outputNames[0];
    return output[outputName].data;
}

function softmax(logits) {
    const max = Math.max(...logits);
    const exps = logits.map(v => Math.exp(v - max));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map(v => v / sum);
}

function topK(probs, k) {
    const indexed = Array.from(probs).map((p, i) => ({ prob: p, idx: i }));
    indexed.sort((a, b) => b.prob - a.prob);
    return indexed.slice(0, k);
}


/**
 * Simple gloss-to-text conversion:
 * - Single Cyrillic letters in sequence → concatenate into a word (fingerspelling)
 * - Multi-char labels → keep as separate words  
 * - 'no_event' → skip
 */
function glossToText(glosses) {
    const SINGLE_LETTER = /^[А-ЯЁа-яё]$/;
    const result = [];
    let letterBuf = '';

    for (const g of glosses) {
        if (g === 'no_event') continue;

        if (SINGLE_LETTER.test(g)) {
            letterBuf += g;
        } else {
            if (letterBuf) {
                result.push(letterBuf);
                letterBuf = '';
            }
            // Capitalize first letter, lowercase the rest for readability
            result.push(g.charAt(0).toUpperCase() + g.slice(1).toLowerCase());
        }
    }
    if (letterBuf) result.push(letterBuf);

    return result.join(' ') || 'Не удалось распознать';
}

// --- VOGinfo Class Filter ---
// Only these 86 classes (52 gestures + 33 dactyl letters + no_event) are considered.
// Restricting from 1000 to 86 classes dramatically improves precision.
const VOGINFO_CLASSES = {
    3: { slovo: "no_event", display: "no_event" },
    4: { slovo: "Ё", display: "Ё" },
    5: { slovo: "А", display: "А" },
    6: { slovo: "Б", display: "Б" },
    8: { slovo: "В", display: "В" },
    12: { slovo: "Г", display: "Г" },
    13: { slovo: "Д", display: "Д" },
    16: { slovo: "Е", display: "Е" },
    17: { slovo: "Ж", display: "Ж" },
    19: { slovo: "З", display: "З" },
    22: { slovo: "И", display: "И" },
    23: { slovo: "Й", display: "Й" },
    24: { slovo: "К", display: "К" },
    27: { slovo: "Л", display: "Л" },
    30: { slovo: "М", display: "М" },
    31: { slovo: "Н", display: "Н" },
    32: { slovo: "О", display: "О" },
    34: { slovo: "П", display: "П" },
    44: { slovo: "Р", display: "Р" },
    48: { slovo: "С", display: "С" },
    54: { slovo: "Т", display: "Т" },
    55: { slovo: "У", display: "У" },
    56: { slovo: "Ф", display: "Ф" },
    58: { slovo: "Х", display: "Х" },
    59: { slovo: "Ц", display: "Ц" },
    61: { slovo: "Ч", display: "Ч" },
    64: { slovo: "Ш", display: "Ш" },
    65: { slovo: "Щ", display: "Щ" },
    66: { slovo: "Ъ", display: "Ъ" },
    67: { slovo: "Ы", display: "Ы" },
    68: { slovo: "Ь", display: "Ь" },
    69: { slovo: "Э", display: "Э" },
    70: { slovo: "Ю", display: "Ю" },
    71: { slovo: "Я", display: "Я" },
    123: { slovo: "быстро", display: "быстро" },
    154: { slovo: "вечер", display: "вечер" },
    165: { slovo: "вкусный", display: "вкусный" },
    212: { slovo: "вчера", display: "вчера" },
    226: { slovo: "говорить", display: "говорить" },
    227: { slovo: "год", display: "год" },
    236: { slovo: "город", display: "город" },
    243: { slovo: "да", display: "да" },
    260: { slovo: "делать", display: "делать" },
    264: { slovo: "день", display: "день" },
    281: { slovo: "добрый", display: "добрый" },
    299: { slovo: "друг", display: "друг" },
    309: { slovo: "есть", display: "есть" },
    320: { slovo: "жаркий", display: "жарко" },
    326: { slovo: "жена", display: "жена" },
    329: { slovo: "женщина", display: "женщина" },
    342: { slovo: "завтра", display: "завтра" },
    367: { slovo: "знать", display: "знать" },
    413: { slovo: "когда", display: "когда" },
    427: { slovo: "кошка", display: "кошка" },
    428: { slovo: "красивый", display: "красивый" },
    440: { slovo: "кто?", display: "кто" },
    468: { slovo: "любить", display: "любить" },
    474: { slovo: "магазин", display: "магазин" },
    488: { slovo: "месяц", display: "месяц" },
    498: { slovo: "много", display: "много" },
    506: { slovo: "муж", display: "муж" },
    509: { slovo: "мужчина", display: "мужчина" },
    552: { slovo: "неделя", display: "неделя" },
    585: { slovo: "ночь", display: "ночь" },
    624: { slovo: "опасный", display: "опасно" },
    643: { slovo: "ответить", display: "отвечать" },
    673: { slovo: "переводить", display: "переводить" },
    681: { slovo: "писать", display: "писать" },
    715: { slovo: "помочь", display: "помогать" },
    718: { slovo: "понять", display: "понимать" },
    729: { slovo: "почему", display: "почему" },
    776: { slovo: "работать", display: "работа" },
    830: { slovo: "сегодня", display: "сегодня" },
    861: { slovo: "слышать", display: "слышащий" },
    869: { slovo: "собака", display: "собака" },
    882: { slovo: "спокойный", display: "спокойный" },
    884: { slovo: "спросить", display: "спрашивать" },
    940: { slovo: "ты", display: "ты" },
    954: { slovo: "утро", display: "утро" },
    957: { slovo: "холодный", display: "холодно" },
    959: { slovo: "хорошо", display: "хорошо" },
    960: { slovo: "хотеть", display: "хотеть" },
    971: { slovo: "человек", display: "человек" },
    982: { slovo: "что", display: "что" },
    990: { slovo: "школа", display: "школа" },
    997: { slovo: "я", display: "я" },
};

// Pre-compute set of valid class indices for fast lookup
const VOGINFO_IDS = new Set(Object.keys(VOGINFO_CLASSES).map(Number));

/**
 * Filter softmax probabilities to only VOGINFO classes, renormalize, return top-K.
 * This is the key improvement: instead of picking from 1000 classes,
 * we redistribute probability mass among ~86 target classes.
 */
function topKFiltered(probs, k) {
    // Extract only VOGINFO class probabilities
    let sum = 0;
    const filtered = [];
    for (const idStr of Object.keys(VOGINFO_CLASSES)) {
        const idx = Number(idStr);
        if (idx < probs.length) {
            filtered.push({ prob: probs[idx], idx });
            sum += probs[idx];
        }
    }
    // Renormalize
    if (sum > 0) {
        for (const f of filtered) f.prob /= sum;
    }
    // Sort descending
    filtered.sort((a, b) => b.prob - a.prob);
    return filtered.slice(0, k);
}

/**
 * Get display label for a class index (uses VOGINFO mapping if available).
 */
function getDisplayLabel(idx) {
    const vc = VOGINFO_CLASSES[idx];
    if (vc) return vc.display;
    return meta.id2label[String(idx)] || `class_${idx}`;
}

// --- Sliding Window Sequence Recognition ---

const WINDOW_SIZE = 30;   // frames per window (will be interpolated to SEQ_LENGTH=64)
const WINDOW_STEP = 10;   // step in frames between windows
const CONFIDENCE_THRESHOLD = 0.15; // raised from 0.10 — with 86 classes, can be stricter

/**
 * Run sliding window classification over an array of raw landmark frames.
 * Each window of WINDOW_SIZE frames is preprocessed and classified independently.
 * Returns array of { label, prob, startFrame, endFrame } for each window.
 */
async function slidingWindowClassify(allFrames, progressCallback) {
    console.log(`[RSL] Sliding window: ${allFrames.length} frames, window=${WINDOW_SIZE}, step=${WINDOW_STEP}`);
    const windows = [];
    const totalWindows = Math.max(1, Math.floor((allFrames.length - WINDOW_SIZE) / WINDOW_STEP) + 1);

    for (let i = 0; i <= allFrames.length - WINDOW_SIZE; i += WINDOW_STEP) {
        const windowFrames = allFrames.slice(i, i + WINDOW_SIZE);

        // Check if window has enough hand detections (non-zero frames)
        const handFrames = windowFrames.filter(f => f.some(v => v !== 0));
        if (handFrames.length < WINDOW_SIZE * 0.1) {
            console.log(`[RSL] Window ${i}-${i+WINDOW_SIZE}: skipped (hand in ${handFrames.length}/${WINDOW_SIZE} frames)`);
            windows.push({
                label: null, prob: 0, idx: -1,
                startFrame: i, endFrame: i + WINDOW_SIZE - 1,
            });
            continue;
        }

        const input = preprocessLandmarks(windowFrames);
        const logits = await runInference(input);
        const probs = softmax(Array.from(logits));
        const top5 = topKFiltered(probs, 5);
        const top1 = top5[0];

        const label = getDisplayLabel(top1.idx);
        console.log(`[RSL] Window ${i}-${i+WINDOW_SIZE}: ${label} ${(top1.prob*100).toFixed(1)}% ${top1.prob >= CONFIDENCE_THRESHOLD ? '✓' : '✗'}`);
        windows.push({
            label: top1.prob >= CONFIDENCE_THRESHOLD ? label : null,
            prob: top1.prob,
            idx: top1.idx,
            top5: top5.map(t => ({ label: getDisplayLabel(t.idx), prob: t.prob, idx: t.idx })),
            startFrame: i,
            endFrame: i + WINDOW_SIZE - 1,
        });

        if (progressCallback) {
            const windowIdx = Math.floor(i / WINDOW_STEP);
            progressCallback(windowIdx + 1, totalWindows);
        }
    }

    // If video is shorter than WINDOW_SIZE, classify the whole thing
    if (allFrames.length > 0 && allFrames.length < WINDOW_SIZE) {
        const input = preprocessLandmarks(allFrames);
        const logits = await runInference(input);
        const probs = softmax(Array.from(logits));
        const top1 = topKFiltered(probs, 1)[0];
        const label = getDisplayLabel(top1.idx);
        console.log(`[RSL] Short video: ${label} ${(top1.prob*100).toFixed(1)}% ${top1.prob >= CONFIDENCE_THRESHOLD ? '✓' : '✗'}`);
        windows.push({
            label: top1.prob >= CONFIDENCE_THRESHOLD ? label : null,
            prob: top1.prob, idx: top1.idx,
            startFrame: 0, endFrame: allFrames.length - 1,
        });
    }

    return windows;
}

/**
 * Majority voting across overlapping windows.
 * For each frame position, all windows that cover it vote.
 * Returns per-frame majority label, then collapses consecutive duplicates.
 */
function collapseWithVoting(windows) {
    if (windows.length === 0) return [];

    // Find frame range
    const maxFrame = Math.max(...windows.map(w => w.endFrame));
    const minFrame = Math.min(...windows.map(w => w.startFrame));

    // Per-frame vote accumulation: label → total probability
    const frameVotes = [];
    for (let f = minFrame; f <= maxFrame; f++) {
        const votes = {};
        for (const w of windows) {
            if (w.label && f >= w.startFrame && f <= w.endFrame) {
                votes[w.label] = (votes[w.label] || 0) + w.prob;
            }
        }
        frameVotes.push(votes);
    }

    // Per-frame winner (normalize accumulated votes to max 1.0)
    const perFrame = frameVotes.map((votes, fi) => {
        const entries = Object.entries(votes);
        if (entries.length === 0) return null;
        entries.sort((a, b) => b[1] - a[1]);
        const totalVotes = entries.reduce((s, e) => s + e[1], 0);
        const normProb = totalVotes > 0 ? entries[0][1] / totalVotes : 0;
        return { label: entries[0][0], prob: normProb };
    });

    // CTC-like collapse: merge consecutive same labels
    const collapsed = [];
    let current = null;
    for (let i = 0; i < perFrame.length; i++) {
        const pf = perFrame[i];
        if (!pf) {
            if (current) { collapsed.push(current); current = null; }
            continue;
        }
        if (current && current.label === pf.label) {
            current.endFrame = minFrame + i;
            current.prob = Math.max(current.prob, pf.prob);
        } else {
            if (current) collapsed.push(current);
            current = {
                label: pf.label,
                prob: pf.prob,
                startFrame: minFrame + i,
                endFrame: minFrame + i,
            };
        }
    }
    if (current) collapsed.push(current);

    // Filter out no_event from final sequence
    return collapsed.filter(c => c.label !== 'no_event');
}

/**
 * Full sequence recognition pipeline for video.
 */
async function recognizeSequence() {
    if (isProcessing) {
        console.log('[RSL] Already processing, ignoring click');
        return;
    }
    const videoEl = document.getElementById('previewVideo');
    if (!videoEl.src && !videoEl.currentSrc) return;

    stopSkeletonPlayback();
    isProcessing = true;
    document.getElementById('progressPanel').style.display = 'block';
    document.getElementById('resultsPanel').style.display = 'none';
    document.getElementById('btnRecognize').disabled = true;
    document.getElementById('btnSequence').disabled = true;
    const btnSkel = document.getElementById('btnSkeleton');
    if (btnSkel) btnSkel.disabled = true;

    try {
        setProgress(5, 'Извлечение landmarks из видео...');
        videoEl.pause();
        videoEl.muted = true;

        const frames = await extractLandmarksFromVideo(videoEl);
        const validCount = frames.filter(f => f.some(v => v !== 0)).length;

        if (validCount === 0) {
            showSequenceResults([], 'Рука не обнаружена ни в одном кадре');
            return;
        }

        console.log(`[RSL] Sequence mode: ${frames.length} total frames, ${validCount} with hand`);
        setProgress(65, `Скользящее окно: ${frames.length} кадров...`);

        const windows = await slidingWindowClassify(frames, (done, total) => {
            const pct = 65 + Math.round((done / total) * 25);
            setProgress(pct, `Классификация: окно ${done}/${total}`);
        });

        console.log('[RSL] Window results:', windows.filter(w => w.label).map(w =>
            `${w.label} (${(w.prob*100).toFixed(1)}%) [f${w.startFrame}-${w.endFrame}]`
        ));

        const sequence = collapseWithVoting(windows);
        console.log('[RSL] Collapsed sequence (with voting):', sequence.map(s => s.label));

        setProgress(100, 'Готово');
        showSequenceResults(sequence, null, windows);

    } catch (err) {
        setProgress(0, 'Ошибка: ' + err.message);
        console.error('[RSL] Sequence pipeline error:', err);
    } finally {
        isProcessing = false;
        document.getElementById('btnRecognize').disabled = false;
        document.getElementById('btnSequence').disabled = false;
        if (btnSkel) btnSkel.disabled = false;
    }
}

/**
 * Display sequence recognition results — timeline of gestures.
 */
function showSequenceResults(sequence, errorMsg, windows) {
    const panel = document.getElementById('resultsPanel');
    const container = document.getElementById('resultsContainer');
    panel.style.display = 'block';

    if (errorMsg || sequence.length === 0) {
        container.innerHTML = `<p style="color:var(--text-dim);text-align:center;">${errorMsg || 'Жесты не распознаны'}</p>`;
        return;
    }

    let html = '<h3 style="margin:0 0 12px;color:var(--text)">Последовательность жестов</h3>';

    // Timeline visualization
    html += '<div class="sequence-timeline">';
    sequence.forEach((s, i) => {
        const pct = (s.prob * 100).toFixed(1);
        html += `
        <div class="sequence-item">
            <div class="sequence-index">${i + 1}</div>
            <div class="sequence-info">
                <div class="sequence-label">${escapeHtml(s.label)}</div>
                <div class="sequence-conf">${pct}%</div>
            </div>
            <div class="sequence-arrow">${i < sequence.length - 1 ? '→' : ''}</div>
        </div>`;
    });
    html += '</div>';

    // Gloss string + simple gloss-to-text
    const glossStr = sequence.map(s => s.label).join(' ');
    const textStr = glossToText(sequence.map(s => s.label));
    html += `
    <div class="translated-text">
        <h3>Глоссы</h3>
        <p>${escapeHtml(glossStr)}</p>
    </div>
    <div class="translated-text">
        <h3>Текст</h3>
        <p>${escapeHtml(textStr)}</p>
    </div>`;

    // Top-5 per window (if windows data available)
    if (windows && windows.length > 0) {
        html += '<h3 style="margin:16px 0 8px;color:var(--text)">Топ-5 по окнам</h3>';
        html += '<div class="windows-top5-container">';
        windows.forEach((w, wi) => {
            if (!w.top5) return;
            const best = w.top5[0];
            const isActive = best.prob >= CONFIDENCE_THRESHOLD;
            html += `<div class="window-top5-col ${isActive ? '' : 'window-inactive'}">`;
            html += `<div class="window-top5-header">Окно ${wi + 1}</div>`;
            w.top5.forEach((t, ti) => {
                const pct = (t.prob * 100).toFixed(1);
                const barW = Math.max(2, t.prob * 100);
                const isTop = ti === 0 && isActive;
                html += `
                <div class="window-top5-row ${isTop ? 'top5-winner' : ''}">
                    <span class="top5-label">${escapeHtml(t.label)}</span>
                    <div class="top5-bar-bg">
                        <div class="top5-bar" style="width:${barW}%"></div>
                    </div>
                    <span class="top5-pct">${pct}%</span>
                </div>`;
            });
            html += '</div>';
        });
        html += '</div>';
    }

    container.innerHTML = html;
}

// --- Pipeline ---
async function recognizeVideo() {
    if (isProcessing) {
        console.log('[RSL] Already processing, ignoring click');
        return;
    }
    const videoEl = document.getElementById('previewVideo');
    if (!videoEl.src && !videoEl.currentSrc) return;

    stopSkeletonPlayback();
    isProcessing = true;
    document.getElementById('progressPanel').style.display = 'block';
    document.getElementById('resultsPanel').style.display = 'none';
    document.getElementById('btnRecognize').disabled = true;
    const btnSeq = document.getElementById('btnSequence');
    if (btnSeq) btnSeq.disabled = true;
    const btnSkel = document.getElementById('btnSkeleton');
    if (btnSkel) btnSkel.disabled = true;

    try {
        setProgress(5, 'Извлечение landmarks из видео...');
        videoEl.pause();
        videoEl.muted = true;

        const frames = await extractLandmarksFromVideo(videoEl);

        if (frames.length === 0) {
            showResults([], 'Рука не обнаружена ни в одном кадре');
            return;
        }

        setProgress(70, 'Препроцессинг...');
        console.log('[RSL] Preprocessing', frames.length, 'frames...');
        const input = preprocessLandmarks(frames);
        console.log('[RSL] Preprocessed, tensor size:', input.length);

        setProgress(85, 'Классификация (ONNX)...');
        const logits = await runInference(input);
        console.log('[RSL] Inference done, logits length:', logits.length);
        const probs = softmax(Array.from(logits));
        const top = topKFiltered(probs, TOP_K);
        console.log('[RSL] Top results (filtered):', top.map(r => getDisplayLabel(r.idx) + ' (' + (r.prob*100).toFixed(1) + '%)'));

        setProgress(100, 'Готово');
        showResults(top);

    } catch (err) {
        setProgress(0, 'Ошибка: ' + err.message);
        console.error('[RSL] Pipeline error:', err);
    } finally {
        isProcessing = false;
        document.getElementById('btnRecognize').disabled = false;
        if (btnSeq) btnSeq.disabled = false;
        if (btnSkel) btnSkel.disabled = false;
    }
}

async function runPipelineOnFrames(framesData) {
    document.getElementById('progressPanel').style.display = 'block';
    document.getElementById('resultsPanel').style.display = 'none';

    try {
        const validFrames = framesData.filter(f => f !== null);
        if (validFrames.length === 0) {
            console.log('[RSL] No hand detected in any frame');
            showResults([], 'Рука не обнаружена');
            showWebcamResult(null);
            return;
        }

        console.log(`[RSL] Captured ${validFrames.length} frames with hand landmarks`);
        setProgress(50, `Получено ${validFrames.length} кадров с рукой`);
        const input = preprocessLandmarks(validFrames);

        setProgress(80, 'Классификация (ONNX)...');
        const logits = await runInference(input);
        const probs = softmax(Array.from(logits));
        const top = topKFiltered(probs, TOP_K);

        // Log to console
        top.forEach((r, i) => {
            const label = getDisplayLabel(r.idx);
            console.log(`[RSL] #${i+1}: ${label} (${(r.prob*100).toFixed(1)}%)`);
        });

        setProgress(100, 'Готово');
        showResults(top);
        showWebcamResult(top);

    } catch (err) {
        setProgress(0, 'Ошибка: ' + err.message);
        console.error('[RSL] Pipeline error:', err);
        showWebcamResult(null);
    }
}

function showWebcamResult(topResults) {
    const overlay = document.getElementById('webcamResultOverlay');
    if (!overlay) return;

    if (!topResults || topResults.length === 0) {
        overlay.classList.remove('visible');
        overlay.textContent = '';
        return;
    }

    const bestLabel = getDisplayLabel(topResults[0].idx);
    const bestConf = (topResults[0].prob * 100).toFixed(1);
    overlay.textContent = `${bestLabel} — ${bestConf}%`;
    overlay.classList.add('visible');

    // Auto-hide after 5 seconds
    clearTimeout(overlay._hideTimer);
    overlay._hideTimer = setTimeout(() => {
        overlay.classList.remove('visible');
    }, 5000);
}

// --- Display Results ---
function showResults(topResults, errorMsg) {
    const panel = document.getElementById('resultsPanel');
    const container = document.getElementById('resultsContainer');
    panel.style.display = 'block';

    if (errorMsg || topResults.length === 0) {
        container.innerHTML = `<p style="color:var(--text-dim);text-align:center;">${errorMsg || 'Нет результатов'}</p>`;
        return;
    }

    let html = '';
    topResults.forEach((r, i) => {
        const label = getDisplayLabel(r.idx);
        const pct = (r.prob * 100).toFixed(1);
        const rankClass = i === 0 ? 'top' : '';
        html += `
        <div class="result-card">
            <div class="result-rank ${rankClass}">#${i + 1}</div>
            <div class="result-info">
                <div class="result-label">${escapeHtml(label)}</div>
                <div class="result-bar-bg">
                    <div class="result-bar-fill" style="width:${pct}%"></div>
                </div>
            </div>
            <div class="result-confidence">${pct}%</div>
        </div>`;
    });

    const bestLabel = getDisplayLabel(topResults[0].idx);
    const bestConf = (topResults[0].prob * 100).toFixed(1);
    html += `
    <div class="translated-text">
        <h3>Распознанный жест</h3>
        <p>${escapeHtml(bestLabel)} (${bestConf}%)</p>
    </div>`;

    container.innerHTML = html;

    requestAnimationFrame(() => {
        container.querySelectorAll('.result-bar-fill').forEach(bar => {
            bar.style.width = bar.style.width;
        });
    });
}

function escapeHtml(str) {
    const div = document.createElement('div');
    div.textContent = str;
    return div.innerHTML;
}

// ===================================================================
// Annotation / Landmark Export
// ===================================================================

/**
 * Build sorted list of VOGinfo classes for the annotation picker.
 */
function getAnnotationClassList() {
    const list = [];
    for (const [id, info] of Object.entries(VOGINFO_CLASSES)) {
        if (info.display === 'no_event') continue;
        list.push({ id: Number(id), slovo: info.slovo, display: info.display });
    }
    list.sort((a, b) => a.display.localeCompare(b.display, 'ru'));
    return list;
}

/**
 * Show annotation modal — user picks a class label, then landmarks are saved.
 * @param {Array} framesData - array of flat landmark arrays (126 floats each), nulls for missing frames
 */
function showAnnotationModal(framesData, nFeatures) {
    nFeatures = nFeatures || N_FEATURES; // default 126
    // Remove null frames (no hand detected)
    const validFrames = framesData.filter(f => f !== null);
    if (validFrames.length === 0) {
        alert('Нет кадров с обнаруженной рукой');
        return;
    }

    // Create modal
    let modal = document.getElementById('annotationModal');
    if (!modal) {
        modal = document.createElement('div');
        modal.id = 'annotationModal';
        modal.className = 'annotation-modal-overlay';
        document.body.appendChild(modal);
    }

    const classes = getAnnotationClassList();
    let optionsHtml = classes.map(c =>
        `<option value="${c.id}">${escapeHtml(c.display)}${c.display !== c.slovo ? ' (' + escapeHtml(c.slovo) + ')' : ''}</option>`
    ).join('');

    modal.innerHTML = `
    <div class="annotation-modal">
        <h3>Разметка жеста</h3>
        <p>${validFrames.length} кадров с landmarks</p>
        <div style="margin:12px 0">
            <label for="annotClassSelect" style="display:block;margin-bottom:4px;font-weight:600">Класс жеста:</label>
            <input type="text" id="annotClassFilter" placeholder="Поиск класса..." style="width:100%;padding:8px;margin-bottom:6px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text)">
            <select id="annotClassSelect" size="10" style="width:100%;padding:4px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text)">
                ${optionsHtml}
            </select>
        </div>
        <div style="display:flex;gap:8px;justify-content:flex-end">
            <button class="btn" onclick="closeAnnotationModal()">Отмена</button>
            <button class="btn btn-primary" onclick="saveAnnotation()">Сохранить</button>
        </div>
    </div>`;

    modal.style.display = 'flex';
    modal._framesData = validFrames;
    modal._nFeatures = nFeatures;

    // Wire up search filter
    const filterInput = document.getElementById('annotClassFilter');
    const select = document.getElementById('annotClassSelect');
    filterInput.oninput = () => {
        const q = filterInput.value.toLowerCase();
        select.innerHTML = classes
            .filter(c => c.display.toLowerCase().includes(q) || c.slovo.toLowerCase().includes(q))
            .map(c => `<option value="${c.id}">${escapeHtml(c.display)}${c.display !== c.slovo ? ' (' + escapeHtml(c.slovo) + ')' : ''}</option>`)
            .join('');
    };
    filterInput.focus();
}

function closeAnnotationModal() {
    const modal = document.getElementById('annotationModal');
    if (modal) modal.style.display = 'none';
}

function saveAnnotation() {
    const modal = document.getElementById('annotationModal');
    const select = document.getElementById('annotClassSelect');
    if (!select.value) {
        alert('Выберите класс жеста');
        return;
    }

    const classId = Number(select.value);
    const info = VOGINFO_CLASSES[classId];
    const frames = modal._framesData;

    annotationDataset.push({
        label: info.display,
        slovo: info.slovo,
        classId: classId,
        frames: frames,
        nFeatures: modal._nFeatures || N_FEATURES,
        numFrames: frames.length,
        timestamp: new Date().toISOString(),
    });

    closeAnnotationModal();
    updateAnnotationBadge();

    // Show dataset panel
    const dp = document.getElementById('datasetPanel');
    if (dp) dp.style.display = 'block';
    console.log(`[RSL] Annotation saved: "${info.display}" (${frames.length} frames). Total samples: ${annotationDataset.length}`);
}

function updateAnnotationBadge() {
    const badges = document.querySelectorAll('.annotation-count');
    badges.forEach(b => {
        b.textContent = annotationDataset.length;
        b.style.display = annotationDataset.length > 0 ? 'inline-flex' : 'none';
    });
    const infoEl = document.getElementById('datasetInfo');
    if (infoEl) infoEl.textContent = `Размечено: ${annotationDataset.length} образцов`;
    // Enable/disable download button
    const dlBtn = document.getElementById('btnDownloadDataset');
    if (dlBtn) dlBtn.disabled = annotationDataset.length === 0;
}

/**
 * Export landmarks from current loaded video (Video tab).
 */
async function exportVideoLandmarks() {
    const videoEl = document.getElementById('previewVideo');
    if (!videoEl.src && !videoEl.currentSrc) {
        alert('Сначала загрузите видео');
        return;
    }

    const btn = document.getElementById('btnExportLandmarks');
    if (btn) btn.disabled = true;

    try {
        document.getElementById('progressPanel').style.display = 'block';
        setProgress(5, 'Извлечение landmarks для разметки...');
        videoEl.pause();
        videoEl.muted = true;

        const frames = await extractLandmarksFromVideo(videoEl);
        setProgress(100, 'Готово');

        showAnnotationModal(frames);
    } catch (err) {
        alert('Ошибка: ' + err.message);
    } finally {
        if (btn) btn.disabled = false;
    }
}

/**
 * Export landmarks from last webcam recording (uses 2-hand data for annotation).
 */
function exportWebcamLandmarks() {
    if (recordedFrames.length === 0) {
        alert('Сначала запишите жест с камеры');
        return;
    }
    // recordedFrames now stores 2-hand data (126 features)
    const data = [...recordedFrames];
    showAnnotationModal(data, N_FEATURES);
}

/**
 * Download accumulated dataset as JSON.
 */
function downloadDataset() {
    if (annotationDataset.length === 0) {
        alert('Датасет пуст');
        return;
    }

    const data = {
        format: 'rsl-landmarks-v1',
        n_features: N_FEATURES,
        created: new Date().toISOString(),
        samples: annotationDataset,
    };

    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rsl_landmarks_${annotationDataset.length}samples_${new Date().toISOString().slice(0,10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
}
