# Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform
## Contributing Guidelines (For Interns / Collaborators)

All interns added as collaborators to this repository must follow the branch workflow below. **Direct commits or pushes to the `main` branch are not allowed.**

> Note: `main` only contains the `LICENSE` and `README.md` — it is not used for active development. There is no need to pull the latest `main` into your branch at any point.

### 1. Branch Naming

- Every intern must create their own branch off `main`, named after themselves.
- Suggested naming convention: `firstname-lastname` (all lowercase, hyphen-separated).
  - Example: `john-doe`, `aisha-khan`

### 2. How to Create Your Branch

**Option A — Clone and push (recommended)**

```bash
# Clone the repository
git clone https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git

# Move into the project folder
cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform

# Create and switch to your own branch (off main)
git checkout -b your-name

# ... make your changes ...

# Stage, commit, and push your changes to YOUR branch only
git add .
git commit -m "Describe your change here"
git push origin your-name
```

**Option B — GitHub UI upload**

1. Go to the repository on GitHub.
2. Switch the branch dropdown from `main` to your own branch (create it first via **Branch: main → View all branches → New branch**, named after yourself).
3. Once on your branch, use **Add file → Upload files** to upload your code.
4. Commit directly to your branch (not `main`).

### 3. Rules

- ❌ Do **not** push or upload code directly to `main`.
- ❌ Do **not** push code to another intern's branch.
- ✅ Only push/upload code to the branch that carries your own name.
- Keep uploading/pushing your code to your branch regularly as you make progress. No pull requests are required — your branch itself is the deliverable.

### 4. Summary

| Action | Allowed? |
|---|---|
| Push to `main` directly | ❌ No |
| Create your own branch from `main` | ✅ Yes |
| Push/upload code to your own branch | ✅ Yes |
| Push/upload code to someone else's branch | ❌ No |
| Open a Pull Request | Not required |



## VisionInspect-AI: Project Documentation

### 5. Project Overview

VisionInspect-AI is a manufacturing defect detection and automated quality inspection platform. It uses deep learning models to identify anomalies in product images.

The current implementation supports the **Bottle category** of the MVTec Anomaly Detection (MVTec AD) dataset.

### 6. Key Features

- Secure login and logout using JWT-based authentication.
- Image upload for automated inspection.
- Three inspection models: PatchCore, Autoencoder, and U-Net.
- Threshold-based anomaly detection.
- Defect heatmap and segmentation visualization.
- CPU-based inference.

### 7. Technology Stack

**Backend**
- Python
- FastAPI
- PyTorch
- NumPy
- Pillow
- PyJWT

**Frontend**
- React
- Vite
- JavaScript
- CSS

**Dataset**
- MVTec Anomaly Detection (MVTec AD)
- Currently supported category: Bottle

### 8. Inspection Models

| Model | Purpose |
|---|---|
| PatchCore | Feature-based anomaly detection |
| Autoencoder | Reconstruction-based anomaly detection |
| U-Net | Experimental pixel-level defect segmentation |

PatchCore is the recommended model for image-level anomaly detection.

U-Net is an experimental segmentation model. Its predicted defect regions should be interpreted as visual indications rather than definitive defect classifications.

### 9. Project Setup

Clone the repository and switch to your own branch following the contribution guidelines above.

Install backend dependencies from the repository root:

```powershell
pip install -r requirements.txt
```

Install frontend dependencies:

```powershell
cd frontend
npm install
cd ..
```

Activate your Python virtual environment before starting the backend.

### 10. Authentication Configuration

Create a local `.env` file in the repository root using `.env.example` as a template.

Configure these environment variables:

- `VISIONINSPECT_USERNAME`
- `VISIONINSPECT_PASSWORD_HASH`
- `VISIONINSPECT_SECRET_KEY`

Replace the example placeholders with your own username, Argon2 password hash, and a securely generated secret key.

**Important:** Never commit or share your `.env` file or authentication secrets. The `.env` file is excluded through `.gitignore`.

### 11. Running the Application

Start the backend from the repository root:

```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open another terminal and start the frontend:

```powershell
cd frontend
npm run dev
```

Open the application at:

`http://localhost:5173/`

Backend API documentation:

`http://127.0.0.1:8000/docs`

Sign in using the credentials configured in `.env`.

### 12. Using the Inspection Platform

1. Sign in to the application.
2. Upload a product image.
3. Select an inspection model.
4. Run the inspection.
5. Review the prediction, anomaly score, and visualization.
6. Log out when finished.

### 13. Dataset and Model Scope

The current trained model checkpoints support the Bottle category.

The original MVTec AD dataset is maintained separately and is not included in this repository. Configure the dataset location according to the project's data configuration instructions.

Model evaluation results are documented in the project's evaluation and results directories.

### 14. Important Notes

- The application currently supports CPU inference.
- Model checkpoints must remain in their expected locations under `models/`.
- U-Net segmentation is experimental.
- The current implementation should not be described as supporting all 15 MVTec AD categories.
- Authentication credentials and secret keys must remain private.
