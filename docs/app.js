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
let recordTimer = null;

// Resolver for MediaPipe callback — set once, resolved per-frame
let mpResolve = null;
let isProcessing = false;

// Skeleton playback state
let skeletonPlaying = false;
let skeletonAnimId = null;

const MODEL_PATH  = 'model/gesture_classifier.onnx';
const META_PATH   = 'model/model_meta.json';
const SEQ_LENGTH  = 64;
const N_FEATURES  = 63;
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
            maxNumHands: 1,
            modelComplexity: 1,
            minDetectionConfidence: 0.5,
            minTrackingConfidence: 0.5,
        });

        // Set onResults ONCE — it resolves the current mpResolve promise
        // Now returns BOTH flat array (for classifier) and landmarks (for drawing)
        mpHands.onResults((results) => {
            if (mpResolve) {
                const resolve = mpResolve;
                mpResolve = null;
                if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
                    const hand = results.multiHandLandmarks[0];
                    const flat = [];
                    for (const lm of hand) {
                        flat.push(lm.x, lm.y, lm.z);
                    }
                    resolve({ flat, landmarks: hand });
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
    } catch (err) {
        alert('Не удалось включить камеру: ' + err.message);
    }
}

function stopWebcam() {
    if (webcamStream) {
        webcamStream.getTracks().forEach(t => t.stop());
        webcamStream = null;
    }
    const vid = document.getElementById('webcamVideo');
    vid.srcObject = null;
    document.getElementById('btnStartCam').style.display = '';
    document.getElementById('btnStopCam').style.display = 'none';
    document.getElementById('btnRecord').disabled = true;
    isRecording = false;
}

function toggleRecording() {
    if (isRecording) return;
    isRecording = true;
    recordedFrames = [];
    const btn = document.getElementById('btnRecord');
    btn.textContent = 'Запись...';
    btn.disabled = true;

    const vid = document.getElementById('webcamVideo');
    const canvas = document.createElement('canvas');
    canvas.width = vid.videoWidth || 640;
    canvas.height = vid.videoHeight || 480;
    const ctx = canvas.getContext('2d');

    // Record frames for 2 seconds at ~15fps
    const fps = 15;
    let count = 0;
    const maxFrames = fps * 2;

    const captureInterval = setInterval(async () => {
        if (count >= maxFrames || !isRecording) {
            clearInterval(captureInterval);
            isRecording = false;
            btn.textContent = 'Записать жест (2 сек)';
            btn.disabled = false;
            if (recordedFrames.length > 0) {
                await runPipelineOnFrames(recordedFrames);
            }
            return;
        }
        ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);

        const result = await extractLandmarksFromCanvas(canvas);
        if (result) recordedFrames.push(result.flat);
        count++;
    }, 1000 / fps);
}

// --- Skeleton Drawing ---

/**
 * Draw hand landmarks and connections on a canvas overlay.
 * @param {HTMLCanvasElement} overlayCanvas - the canvas to draw on
 * @param {Array} landmarks - array of 21 {x, y, z} objects (normalized 0..1)
 * @param {number} videoWidth - actual video pixel width
 * @param {number} videoHeight - actual video pixel height
 */
function drawHandSkeleton(overlayCanvas, landmarks, videoWidth, videoHeight) {
    const ctx = overlayCanvas.getContext('2d');

    // Match canvas resolution to video so coordinates line up
    overlayCanvas.width = videoWidth;
    overlayCanvas.height = videoHeight;
    ctx.clearRect(0, 0, videoWidth, videoHeight);

    if (!landmarks || landmarks.length < 21) return;

    // Convert normalized coords to pixel coords
    const pts = landmarks.map(lm => ({
        x: lm.x * videoWidth,
        y: lm.y * videoHeight,
    }));

    // Draw connections (lines between landmarks)
    ctx.lineWidth = 3;
    for (const [i0, i1] of HAND_CONNECTIONS) {
        ctx.strokeStyle = getConnectionColor(i0, i1);
        ctx.beginPath();
        ctx.moveTo(pts[i0].x, pts[i0].y);
        ctx.lineTo(pts[i1].x, pts[i1].y);
        ctx.stroke();
    }

    // Draw landmark dots
    for (let i = 0; i < pts.length; i++) {
        // Bigger dots for wrist (0) and fingertips (4,8,12,16,20)
        const isTip = (i === 0 || i === 4 || i === 8 || i === 12 || i === 16 || i === 20);
        const radius = isTip ? 6 : 4;

        ctx.fillStyle = '#FFFFFF';
        ctx.strokeStyle = '#000000';
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.arc(pts[i].x, pts[i].y, radius, 0, 2 * Math.PI);
        ctx.fill();
        ctx.stroke();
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
        if (result && result.landmarks) {
            drawHandSkeleton(overlay, result.landmarks, videoEl.videoWidth, videoEl.videoHeight);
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
            frames.push(result.flat);
            handDetected++;
            // Draw skeleton on overlay during extraction — user sees it
            drawHandSkeleton(overlay, result.landmarks, videoEl.videoWidth, videoEl.videoHeight);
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

    // Pad/truncate each frame to n_features
    const padded = framesData.map(f => {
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

// --- Sliding Window Sequence Recognition ---

const WINDOW_SIZE = 30;   // frames per window (will be interpolated to SEQ_LENGTH=64)
const WINDOW_STEP = 10;   // step in frames between windows
const CONFIDENCE_THRESHOLD = 0.05; // minimum confidence to accept a gesture

/**
 * Run sliding window classification over an array of raw landmark frames.
 * Each window of WINDOW_SIZE frames is preprocessed and classified independently.
 * Returns array of { label, prob, startFrame, endFrame } for each window.
 */
async function slidingWindowClassify(allFrames, progressCallback) {
    console.log(`[RSL] slidingWindowClassify called: ${allFrames.length} frames, WINDOW_SIZE=${WINDOW_SIZE}, WINDOW_STEP=${WINDOW_STEP}`);
    console.log(`[RSL] First frame type: ${typeof allFrames[0]}, isArray: ${Array.isArray(allFrames[0])}, length: ${allFrames[0] ? allFrames[0].length : 'N/A'}`);
    console.log(`[RSL] Loop condition: i <= ${allFrames.length - WINDOW_SIZE}, will produce ${Math.floor((allFrames.length - WINDOW_SIZE) / WINDOW_STEP) + 1} windows`);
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
        const top1 = topK(probs, 1)[0];

        const label = meta.id2label[String(top1.idx)] || `class_${top1.idx}`;
        console.log(`[RSL] Window ${i}-${i+WINDOW_SIZE}: ${label} (${(top1.prob*100).toFixed(1)}%) ${top1.prob >= CONFIDENCE_THRESHOLD ? 'ACCEPT' : 'REJECT (<threshold)'}`);
        windows.push({
            label: top1.prob >= CONFIDENCE_THRESHOLD ? label : null,
            prob: top1.prob,
            idx: top1.idx,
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
        const top1 = topK(probs, 1)[0];
        const label = meta.id2label[String(top1.idx)] || `class_${top1.idx}`;
        console.log(`[RSL] Window ${i}-${i+WINDOW_SIZE}: ${label} (${(top1.prob*100).toFixed(1)}%) ${top1.prob >= CONFIDENCE_THRESHOLD ? 'ACCEPT' : 'REJECT (<threshold)'}`);
        windows.push({
            label: top1.prob >= CONFIDENCE_THRESHOLD ? label : null,
            prob: top1.prob, idx: top1.idx,
            startFrame: 0, endFrame: allFrames.length - 1,
        });
    }

    return windows;
}

/**
 * CTC-like collapse: remove consecutive duplicates and nulls.
 * Returns array of { label, prob, startFrame, endFrame } — merged spans.
 */
function collapseSequence(windows) {
    const collapsed = [];
    let current = null;

    for (const w of windows) {
        if (w.label === null) {
            // Gap — flush current
            if (current) { collapsed.push(current); current = null; }
            continue;
        }
        if (current && current.label === w.label) {
            // Same gesture — extend span, keep max probability
            current.endFrame = w.endFrame;
            current.prob = Math.max(current.prob, w.prob);
        } else {
            // New gesture
            if (current) collapsed.push(current);
            current = { ...w };
        }
    }
    if (current) collapsed.push(current);

    return collapsed;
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

        const sequence = collapseSequence(windows);
        console.log('[RSL] Collapsed sequence:', sequence.map(s => s.label));

        setProgress(100, 'Готово');
        showSequenceResults(sequence);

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
function showSequenceResults(sequence, errorMsg) {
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
        const top = topK(probs, TOP_K);
        console.log('[RSL] Top results:', top.map(r => meta.id2label[String(r.idx)] + ' (' + (r.prob*100).toFixed(1) + '%)'));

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
        const top = topK(probs, TOP_K);

        // Log to console
        top.forEach((r, i) => {
            const label = meta.id2label[String(r.idx)] || `class_${r.idx}`;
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

    const bestLabel = meta.id2label[String(topResults[0].idx)] || '';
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
        const label = meta.id2label[String(r.idx)] || `class_${r.idx}`;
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

    const bestLabel = meta.id2label[String(topResults[0].idx)] || '';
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
