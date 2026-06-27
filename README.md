\# 🫁 Explainable AI for Chest X-Ray Diagnosis



An end-to-end Explainable AI pipeline for chest X-ray classification 

using 4 deep learning architectures with 3 XAI methods.



\## 🔬 Models Trained

| Model | Val Accuracy |

|---|---|

| EfficientNet B0 | 93.8% |

| DenseNet121 | 81.2% |

| ResNet101 | 100% |

| VGG16 | 98.4% |



\## 🧠 XAI Methods

\- \*\*Grad-CAM\*\* — WHERE the model looked

\- \*\*LIME\*\* — WHICH regions mattered

\- \*\*SHAP\*\* — HOW MUCH each pixel contributed



\## 🛠️ Tech Stack

PyTorch · Grad-CAM · LIME · SHAP · Streamlit · OpenCV



\## 📊 Dataset

\[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

— 5,216 training images · 2 classes: NORMAL / PNEUMONIA



\## 🚀 Run Locally

pip install -r requirements.txt

streamlit run app/main.py

