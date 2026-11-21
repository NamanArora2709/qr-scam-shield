# QR SCAM SHIELD v2.0
## A Multi-Modal Computer Vision & Machine Learning Framework for Real-Time Quishing, Physical Tamper, and Payment Fraud Detection

**Department of Computer Science & Engineering**  
**Thapar Institute of Engineering & Technology, Patiala – 147004, Punjab**  
*Academic Year: 2026 – 2027*

---

### Project Metadata & Student Credentials

| Parameter | Details |
| :--- | :--- |
| **Project Title** | QR Scam Shield v2.0 |
| **Subtitle** | Multi-Modal Deep Learning, Physical Surface Forensics & Machine Learning Quishing Defense |
| **Degree Award** | Bachelor of Engineering in Computer Science & Engineering |
| **Candidate 1** | **Naman Arora** (Roll No: `1024160029`) |
| **Candidate 2** | **Prabrajwin Singh** (Roll No: `1024160024`) |
| **Institution** | Thapar Institute of Engineering and Technology (Deemed University) |
| **Department** | Computer Science & Engineering |
| **Submission** | Saturday Major Project Review / Faculty Evaluation |

---

## Executive Summary & Abstract

Quick Response (QR) codes have achieved universal penetration across retail payments, mobile identity, authentication, and logistics. However, the physical opacity of two-dimensional barcodes—in which humans cannot visually inspect the embedded payload—has enabled an unprecedented wave of **Quishing** (QR Phishing), reverse payment traps, and physical sticker overlay attacks.

Standard smartphone decoders operate under an implicit trust model: they localize the barcode, execute Reed-Solomon decoding, and immediately present or navigate to the target URI. This leaves users defenseless against visual typosquatting, outbound P2P transfers, and damaged surface tampering.

**QR Scam Shield v2.0** solves this paradigm through a multi-modal cyber-physical defense framework:
1. **Intelligent Localization:** A fine-tuned **YOLOv8** object detector localizes distorted, angled, and cluttered QR targets in real-time.
2. **7-Stage Preprocessing & Edge-Clipped Reconstruction:** A robust multi-stage filter cascade featuring an innovative Stage 7 algorithm that mathematically reconstructs severed finder patterns caused by mechanical sticker trimming.
3. **23-Dimensional Feature Extraction:** Joint extraction of 14 physical surface vision metrics (Laplacian blur, Sobel edge density, HOG, Local Binary Patterns, ISO quiet zone ratio) alongside 9 cyber lexical metrics (suspicious keywords, brand typosquatting, high-risk TLDs, and payment protocol markers).
4. **Zero-Trust Override Engine:** Pre-emptive deterministic rules intercept high-consequence attacks (such as reverse P2P merchant transfers and brand typosquatting) before statistical scoring.
5. **Gradient-Boosted ML (XGBoost):** Classifies the remaining feature space across 5,941 samples, achieving **99.58% test accuracy**, **99.83% scam recall**, and a **0.9998 ROC-AUC**.

---

## Chapter Summary Table

| Chapter | Topic | Key Technical Highlights |
| :--- | :--- | :--- |
| **Ch 1** | Introduction & Problem Definition | Quishing threat vectors, EMVCo/UPI reverse traps, opacity vulnerabilities |
| **Ch 2** | Literature Survey | ISO/IEC 18004 mechanics, YOLO object detection, lexical analysis, surface forensics |
| **Ch 3** | System Architecture & Methodology | YOLOv8 pipeline, 7-stage decoder, Stage 7 edge reconstruction, 23 features, Zero-Trust |
| **Ch 4** | Dataset Design & Augmentation | 5,941 curated samples, active quishing ingestion, projective homography & glare masks |
| **Ch 5** | Implementation & Deployment | FastAPI, Docker CPU optimization (168MB RAM), HTML5 cyber dashboard |
| **Ch 6** | Experimental Results | 99.58% accuracy, 99.83% recall, ROC-AUC 0.9998, 115ms total latency |
| **Ch 7** | Real-World Forensic Case Studies | eBay seller quishing, P2P reverse trap, Vinted typosquatting, Cielo edge-cut |
| **Ch 8** | Conclusion & Future Scope | Summary of contributions, MobileViT INT8 quantization, mobile SDK |

---

## Core Algorithmic Formulations

### 1. Stage 7 Edge-Clipped Finder Pattern Reconstruction
When an attacker mechanically clips the outer border of a QR sticker, standard decoders fail because the outer $1:1:3:1:1$ finder pattern ratio is disrupted.
The Stage 7 algorithm recovers the matrix by calculating module pitch $w_m$ from internal timing modules:
$$w_m = \frac{\|C_{\text{TL}} - C_{\text{TR}}\|}{N_{\text{modules}} - 7}$$
and synthesizing the missing perimeter border outward to re-anchor the perspective homography.

### 2. XGBoost Regularized Objective
$$\mathcal{L}(\theta) = \sum_{i=1}^n \left[ y_i \ln(1 + e^{-\hat{y}_i}) + (1 - y_i) \ln(1 + e^{\hat{y}_i}) \right] + \sum_{k=1}^K \left( \gamma T_k + \frac{1}{2}\lambda \|w_k\|^2 \right)$$

---

## Complete LaTeX Source File Available

The complete, compilation-ready LaTeX source file formatted specifically for academic submission at **Thapar Institute of Engineering & Technology** is saved at:
- **`COLLEGE_REPORT.tex`** (in `D:\QR_Scam_Project\COLLEGE_REPORT.tex`)

It includes:
- Authentic vector TikZ TIET academic crest (100% transparent background, scalable to any resolution).
- Formal Cover Page, Certificate of Approval, Candidate's Declaration, Acknowledgements, and Abstract.
- Complete 8-Chapter comprehensive project documentation with IEEE bibliographic references.
