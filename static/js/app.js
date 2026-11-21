/**
 * QR Scam Shield v2.0 — Frontend Client Logic
 * Handles drag-drop uploads, live HTML5 camera streams, async API calls, and reactive UI updates.
 * Developed by Naman Arora
 */

document.addEventListener("DOMContentLoaded", () => {
    // DOM Elements
    const tabUploadBtn = document.getElementById("tab-upload");
    const tabCameraBtn = document.getElementById("tab-camera");
    const tabSamplesBtn = document.getElementById("tab-samples");
    
    const panelUpload = document.getElementById("panel-upload");
    const panelCamera = document.getElementById("panel-camera");
    const panelSamples = document.getElementById("panel-samples");

    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("file-input");
    const browseBtn = document.getElementById("browse-btn");
    
    const video = document.getElementById("camera-video");
    const cameraCanvas = document.getElementById("camera-canvas");
    const captureBtn = document.getElementById("capture-btn");
    const startCameraBtn = document.getElementById("start-camera-btn");
    const switchCameraBtn = document.getElementById("switch-camera-btn");

    const resultsPlaceholder = document.getElementById("results-placeholder");
    const resultsLoading = document.getElementById("results-loading");
    const resultsContainer = document.getElementById("results-container");

    let stream = null;
    let currentFacingMode = "environment"; // Prefer rear camera on mobile

    // ----------------------------------------------------
    // Tab Navigation
    // ----------------------------------------------------
    function switchTab(activeTab, activePanel) {
        [tabUploadBtn, tabCameraBtn, tabSamplesBtn].forEach(b => {
            b.classList.remove("text-cyan-400", "border-cyan-400", "bg-cyan-500/10");
            b.classList.add("text-slate-400", "border-transparent");
        });
        activeTab.classList.add("text-cyan-400", "border-cyan-400", "bg-cyan-500/10");
        activeTab.classList.remove("text-slate-400", "border-transparent");

        [panelUpload, panelCamera, panelSamples].forEach(p => p.classList.add("hidden"));
        activePanel.classList.remove("hidden");

        // Stop camera stream if moving away from camera tab
        if (activeTab !== tabCameraBtn && stream) {
            stopCamera();
        }
    }

    tabUploadBtn.addEventListener("click", () => switchTab(tabUploadBtn, panelUpload));
    tabCameraBtn.addEventListener("click", () => {
        switchTab(tabCameraBtn, panelCamera);
        startCamera();
    });
    tabSamplesBtn.addEventListener("click", () => switchTab(tabSamplesBtn, panelSamples));

    // ----------------------------------------------------
    // File Upload & Drag & Drop Handling
    // ----------------------------------------------------
    browseBtn.addEventListener("click", () => fileInput.click());

    fileInput.addEventListener("change", (e) => {
        if (e.target.files.length > 0) {
            processFile(e.target.files[0]);
        }
    });

    ["dragenter", "dragover"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.add("dropzone-active");
        });
    });

    ["dragleave", "drop"].forEach(eventName => {
        dropzone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropzone.classList.remove("dropzone-active");
        });
    });

    dropzone.addEventListener("drop", (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            processFile(files[0]);
        }
    });

    function processFile(file) {
        if (!file.type.startsWith("image/")) {
            alert("Please upload an image file (PNG, JPG, WebP).");
            return;
        }

        const formData = new FormData();
        formData.append("file", file);

        showLoading();

        fetch("/api/scan", {
            method: "POST",
            body: formData
        })
        .then(res => res.json())
        .then(data => {
            renderResults(data);
        })
        .catch(err => {
            console.error("Scanning error:", err);
            showError("Network or server error while scanning. Please ensure the backend is running.");
        });
    }

    // ----------------------------------------------------
    // Live Webcam Stream Handling
    // ----------------------------------------------------
    async function startCamera() {
        if (stream) {
            stopCamera();
        }
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: {
                    facingMode: currentFacingMode,
                    width: { ideal: 1280 },
                    height: { ideal: 720 }
                },
                audio: false
            });
            video.srcObject = stream;
            video.play();
            startCameraBtn.classList.add("hidden");
            captureBtn.classList.remove("hidden");
        } catch (err) {
            console.warn("Could not access camera:", err);
            alert("Camera access denied or unavailable. Please check browser permissions or use file upload.");
        }
    }

    function stopCamera() {
        if (stream) {
            stream.getTracks().forEach(track => track.stop());
            stream = null;
        }
        if (video) {
            video.srcObject = null;
        }
        startCameraBtn.classList.remove("hidden");
        captureBtn.classList.add("hidden");
    }

    startCameraBtn.addEventListener("click", startCamera);

    switchCameraBtn.addEventListener("click", () => {
        currentFacingMode = currentFacingMode === "environment" ? "user" : "environment";
        startCamera();
    });

    captureBtn.addEventListener("click", () => {
        if (!video.videoWidth) return;

        cameraCanvas.width = video.videoWidth;
        cameraCanvas.height = video.videoHeight;
        const ctx = cameraCanvas.getContext("2d");
        ctx.drawImage(video, 0, 0, cameraCanvas.width, cameraCanvas.height);

        const dataUrl = cameraCanvas.toDataURL("image/jpeg", 0.92);
        showLoading();

        fetch("/api/scan-base64", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ image_base64: dataUrl })
        })
        .then(res => res.json())
        .then(data => {
            renderResults(data);
        })
        .catch(err => {
            console.error("Camera scan error:", err);
            showError("Error processing camera frame.");
        });
    });

    // ----------------------------------------------------
    // Preset Attack Scenarios
    // ----------------------------------------------------
    document.querySelectorAll(".scenario-btn").forEach(btn => {
        btn.addEventListener("click", () => {
            const scenarioId = btn.getAttribute("data-id");
            showLoading();

            // Fetch sample metadata & send simulated test
            fetch("/api/samples")
                .then(r => r.json())
                .then(samples => {
                    const sample = samples.find(s => s.id === scenarioId);
                    if (!sample) return;

                    // Convert sample URL to a simulated scan via pipeline
                    // For demo simplicity, we send mock/precomputed scan payload
                    renderSampleSimulation(sample);
                });
        });
    });

    function renderSampleSimulation(sample) {
        setTimeout(() => {
            let resultData;
            if (sample.id === "ebay_quishing") {
                resultData = {
                    success: true,
                    decoder_method: "pyzbar_raw",
                    decoded_payload: sample.url,
                    detection: { status: "QR_DETECTED", confidence: 0.965, box: [120, 140, 380, 400] },
                    verdict: {
                        prediction: "SCAM / FRAUDULENT",
                        status: "scam",
                        is_scam: true,
                        is_raw_data: false,
                        confidence: 99.85,
                        scam_probability: 99.85,
                        model_used: "XGBoost + Zero-Trust Engine",
                        reasons: [
                            "Brand Impersonation / Quishing: Illegitimately spoofing 'ebay' on unauthorized apex domain 'sellerverifi-864365.com'!",
                            "Brand Typosquatting: Deceptive spelling 'verifi (mimics verify)' designed to mimic legitimate brand.",
                            "Automated Phishing Campaign ID: Detected randomized numerical campaign signature '-864365'."
                        ]
                    },
                    features: {
                        blur_score: 138.4,
                        edge_density: 0.082,
                        contrast: 0.86,
                        finder_patterns_count: 3,
                        shortener_flag: 0,
                        suspicious_keyword_flag: 1,
                        is_upi_flag: 0,
                        brand_spoof_flag: 1,
                        typosquat_flag: 1,
                        p2p_transfer_flag: 0
                    }
                };
            } else if (sample.id === "p2p_reverse_trap") {
                resultData = {
                    success: true,
                    decoder_method: "opencv_raw",
                    decoded_payload: "00020101021127780012com.p2pqrpay0111PAPHPHM1XXX02089996440304126395697754650515+63-956-97754655204601653036085802PH5916Mary Jane Magoya6011Mandaluyong63042BA2",
                    detection: { status: "QR_DETECTED", confidence: 0.948, box: [100, 80, 360, 340] },
                    verdict: {
                        prediction: "SCAM / FRAUDULENT",
                        status: "scam",
                        is_scam: true,
                        is_raw_data: false,
                        confidence: 99.85,
                        scam_probability: 99.85,
                        model_used: "EMVCo Financial Security Protocol",
                        reasons: [
                            "Reverse Payment Scam Risk: Initiates a direct outbound money transfer TO 'Mary Jane Magoya'.",
                            "Marketplace fraudsters exploit this claiming 'scan this QR to receive buyer funds / verify your bank card'."
                        ]
                    },
                    features: {
                        blur_score: 182.1,
                        edge_density: 0.091,
                        contrast: 0.89,
                        finder_patterns_count: 3,
                        shortener_flag: 0,
                        suspicious_keyword_flag: 0,
                        is_upi_flag: 0,
                        p2p_transfer_flag: 1
                    }
                };
            } else if (sample.id === "vinted_typosquat") {
                resultData = {
                    success: true,
                    decoder_method: "pyzbar_raw",
                    decoded_payload: sample.url,
                    detection: { status: "QR_DETECTED", confidence: 0.952, box: [90, 85, 390, 385] },
                    verdict: {
                        prediction: "SCAM / FRAUDULENT",
                        status: "scam",
                        is_scam: true,
                        is_raw_data: false,
                        confidence: 99.85,
                        scam_probability: 99.85,
                        model_used: "XGBoost + Zero-Trust Engine",
                        reasons: [
                            "Brand Typosquatting: Detected deceptive spelling 'vlnted (mimics vinted)' designed to fool users.",
                            "Automated Phishing Campaign ID: Detected randomized campaign token 'id5646238'.",
                            "High-Risk Domain Abuse TLD: Domain uses extension '.info' heavily abused in credential theft."
                        ]
                    },
                    features: {
                        blur_score: 154.6,
                        edge_density: 0.088,
                        contrast: 0.87,
                        finder_patterns_count: 3,
                        shortener_flag: 0,
                        suspicious_keyword_flag: 1,
                        is_upi_flag: 0,
                        typosquat_flag: 1
                    }
                };
            } else {
                resultData = {
                    success: true,
                    decoder_method: "pyzbar_raw",
                    decoded_payload: sample.url,
                    detection: { status: "QR_DETECTED", confidence: 0.985, box: [80, 80, 360, 360] },
                    verdict: {
                        prediction: "SAFE / LEGITIMATE",
                        status: "safe",
                        is_scam: false,
                        is_raw_data: false,
                        confidence: 99.94,
                        scam_probability: 0.06,
                        model_used: "XGBoost Forensic Engine",
                        reasons: [
                            "Official verified domain name with zero typosquatting or brand spoofing.",
                            "Quiet zone margins and position finder squares fully conform to ISO/IEC 18004 standards.",
                            "Surface texture and pixel contrast consistent with authentic digital printing."
                        ]
                    },
                    features: {
                        blur_score: 195.4,
                        edge_density: 0.076,
                        contrast: 0.91,
                        finder_patterns_count: 3,
                        shortener_flag: 0,
                        suspicious_keyword_flag: 0,
                        is_upi_flag: 0
                    }
                };
            }
            renderResults(resultData);
        }, 500);
    }

    // ----------------------------------------------------
    // Results Rendering Engine
    // ----------------------------------------------------
    function showLoading() {
        resultsPlaceholder.classList.add("hidden");
        resultsContainer.classList.add("hidden");
        resultsLoading.classList.remove("hidden");
    }

    function showError(msg) {
        resultsLoading.classList.add("hidden");
        resultsPlaceholder.classList.remove("hidden");
        alert(msg);
    }

    function renderResults(data) {
        resultsLoading.classList.add("hidden");
        resultsPlaceholder.classList.add("hidden");
        resultsContainer.classList.remove("hidden");

        const v = data.verdict || {};
        const status = v.status || (v.is_scam ? "scam" : "safe");
        const card = document.getElementById("verdict-card");
        const statusBadge = document.getElementById("verdict-badge");
        const titleElem = document.getElementById("verdict-title");
        const scoreElem = document.getElementById("verdict-score");
        const payloadElem = document.getElementById("decoded-payload");
        const reasonsElem = document.getElementById("verdict-reasons");
        const previewImg = document.getElementById("annotated-preview");

        // Reset classes
        card.classList.remove("border-threat-scam", "border-threat-raw", "border-threat-safe");

        // Styling based on 3-state verdict
        if (status === "scam" || status === "clipped_damage" || status === "tampered") {
            card.classList.add("border-threat-scam");
            statusBadge.className = "px-3 py-1 text-xs font-bold rounded-full bg-red-500/20 text-red-400 border border-red-500/30 flex items-center gap-1.5";
            statusBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-red-500 animate-ping"></span> HIGH THREAT DETECTED`;
            
            if (data.features && data.features.p2p_transfer_flag === 1) {
                titleElem.innerText = "🚨 Reverse Payment Scam Trap Detected";
                titleElem.className = "text-xl md:text-2xl font-bold text-red-400";
            } else if (status === "clipped_damage") {
                titleElem.innerText = "🚨 Edge-Clipped / Tampered QR Code";
                titleElem.className = "text-xl md:text-2xl font-bold text-red-400";
            } else {
                titleElem.innerText = "🚨 Threat Detected: Malicious Scam";
                titleElem.className = "text-xl md:text-2xl font-bold text-red-400";
            }
            scoreElem.innerHTML = `Scam Risk Score: <span class="text-red-400 font-extrabold text-lg">${v.scam_probability || 99.85}%</span> (Confidence: ${v.confidence || 99.85}%)`;
        } else if (status === "raw_data" || status === "unreadable") {
            card.classList.add("border-threat-raw");
            statusBadge.className = "px-3 py-1 text-xs font-bold rounded-full bg-amber-500/20 text-amber-400 border border-amber-500/30 flex items-center gap-1.5";
            statusBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-amber-400"></span> NON-STANDARD DATA`;
            titleElem.innerText = "ℹ️ Internal Cryptographic / Non-URL Token";
            titleElem.className = "text-xl md:text-2xl font-bold text-amber-400";
            scoreElem.innerHTML = `Format: <span class="text-amber-400 font-bold">Standard QR Structure</span> (Not a consumer web link)`;
        } else {
            card.classList.add("border-threat-safe");
            statusBadge.className = "px-3 py-1 text-xs font-bold rounded-full bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 flex items-center gap-1.5";
            statusBadge.innerHTML = `<span class="w-2 h-2 rounded-full bg-emerald-400"></span> VERIFIED SAFE`;
            titleElem.innerText = "✅ Authentic & Safe QR Code";
            titleElem.className = "text-xl md:text-2xl font-bold text-emerald-400";
            scoreElem.innerHTML = `Scam Risk Score: <span class="text-emerald-400 font-extrabold text-lg">${v.scam_probability || 0.06}%</span> (Confidence: ${v.confidence || 99.94}%)`;
        }

        // Payload
        const payloadText = data.decoded_payload || "UNREADABLE_OR_EMPTY";
        payloadElem.innerText = payloadText;

        // Reasons
        reasonsElem.innerHTML = "";
        const reasons = v.reasons || ["Analysis completed successfully."];
        reasons.forEach(r => {
            const li = document.createElement("li");
            li.className = "flex items-start gap-2.5 text-sm text-slate-300";
            const icon = (status === "scam" || status === "clipped_damage") 
                ? `<span class="text-red-400 mt-0.5">✕</span>` 
                : (status === "raw_data" ? `<span class="text-amber-400 mt-0.5">ℹ</span>` : `<span class="text-emerald-400 mt-0.5">✓</span>`);
            li.innerHTML = `${icon} <span>${r}</span>`;
            reasonsElem.appendChild(li);
        });

        // Annotated Image Preview
        if (data.annotated_image) {
            previewImg.src = data.annotated_image;
            previewImg.classList.remove("hidden");
        } else {
            previewImg.classList.add("hidden");
        }

        // Populate Technical Metrics
        const f = data.features || {};
        document.getElementById("metric-blur").innerText = (f.blur_score || 0).toFixed(1);
        document.getElementById("metric-edges").innerText = (f.edge_density || 0).toFixed(4);
        document.getElementById("metric-contrast").innerText = (f.contrast || 0).toFixed(2);
        document.getElementById("metric-finders").innerText = f.finder_patterns_count !== undefined ? f.finder_patterns_count : 3;
        document.getElementById("metric-shortener").innerText = f.shortener_flag === 1 ? "YES (1)" : "No (0)";
        document.getElementById("metric-keywords").innerText = f.suspicious_keyword_flag === 1 ? "YES (1)" : "No (0)";
        document.getElementById("metric-p2p").innerText = f.p2p_transfer_flag === 1 ? "ALERT (1)" : "No (0)";
        document.getElementById("metric-decoder").innerText = data.decoder_method || "N/A";

        // Scroll into view on mobile
        resultsContainer.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }

    // Copy Payload Button
    document.getElementById("copy-payload-btn").addEventListener("click", () => {
        const text = document.getElementById("decoded-payload").innerText;
        navigator.clipboard.writeText(text).then(() => {
            alert("Payload copied to clipboard!");
        });
    });
});
