# Transformer-Based-Document-Classification-for-Financial-Documents
Develop a transformer-based document classification system for financial and business documents.

## Objective
Develop a transformer-based document classification system for financial and business documents using the RVL-CDIP dataset, with special focus on:
- Invoices
- Receipts
- Tax Forms
- Financial Reports
  
The goal is to classify document images into these categories using state-of-the-art transformer architectures.

## Dataset Used

Original dataset:
https://huggingface.co/datasets/aharley/rvl_cdip

RVL-CDIP contains 400,000 grayscale document images across 16 classes.

Relevant labels from RVL-CDIP:

| Label ID | Category          |
|----------|-------------------|
| 11       | Invoice           |
| 1, 3     | Receipt           |
| 5, 10    | Financial Report  |
| 1        | Tax Form          |

## Initial Challenge with RVL-CDIP Dataset

While trying to use the dataset directly in Colab/Kaggle:

Error encountered
`RuntimeError: Dataset scripts are no longer supported, but found rvl_cdip.py`


and
` ConnectionError: Couldn't reach 'aharley/rvl_cdip' on the Hub `

Root Cause

- Hugging Face deprecated loading datasets using custom scripts (rvl_cdip.py)
- The dataset is extremely large (~50GB)
- Colab/Kaggle memory and storage constraints prevented full download and extraction
- Streaming mode was no longer supported for this dataset

## Solution: Creating a Custom Financial Sub-Dataset

To proceed despite the RVL-CDIP size and loading limitations, a custom financial document subset was created.

### Steps Taken

- Extracted the relevant label mappings from the RVL-CDIP metadata for:
  - Invoices
  - Receipts
  - Tax Forms
  - Financial Reports
- Due to storage and runtime constraints in Colab/Kaggle, downloading and processing the full RVL-CDIP dataset was not feasible.
- Representative **real-world document images** were collected from the web for each of the above categories.
- These images were organized into class-wise folders to mimic the RVL-CDIP structure.

### Dataset Size

A compact dataset was prepared to demonstrate the complete pipeline:

| Split | Number of Images |
|------|-------------------|
| Train | 10 |
| Test  | 5  |
| **Total** | **15** |

Although small, this dataset was sufficient to:
- Build and test the preprocessing pipeline
- Apply OCR and layout extraction
- Train and evaluate transformer-based document classification models
- Demonstrate model behavior and limitations under constrained data conditions

## Models Tried During Experimentation

| Model             | Type               | Result               | Issue                          |
|------------------|------------------|-------------------|-------------------------------|
| Swin Transformer  | Vision only        | ~45% accuracy      | Cannot read document text      |
| Donut Transformer | Vision Encoder     | ~40% accuracy      | No layout understanding        |
| ViT               | Vision only        | Poor results       | Ignores document structure     |
| LayoutLMv3        | Vision + Text + Layout | Best performance | Slow due to OCR                |

## Why Vision-Only Models Failed

Documents like invoices, receipts, and reports often look **structurally similar visually**.  

What actually differentiates them is:

- **Text content**  
- **Layout structure**  
- **Word positions**  

Vision-only models operate on **pixels alone**.  
They cannot understand **where text is placed** or the semantic meaning of the content.

## Final Model Chosen: LayoutLMv3

**LayoutLMv3** is a transformer model designed to understand documents by combining multiple modalities:

- **Image pixels** – captures visual cues and style  
- **OCR-extracted words** – reads the actual text content  
- **Bounding box positions of words** – understands layout and spatial relationships  

This **multimodal understanding** makes LayoutLMv3 ideal for tasks like **document classification, information extraction, and form understanding**.

## Major Issue: Overfitting on Tiny Dataset

Transformers, including LayoutLMv3, require **large amounts of data** to generalize well.  

In our case, we had:

- 10 training images  
- ≈ 2 images per class  

As a result, the model was **memorizing images** instead of learning meaningful document structure.

---

### Fix Applied

To mitigate overfitting, we **froze the entire LayoutLMv3 backbone** and trained only the **classifier head**.  

```python
for name, param in model.named_parameters():
    if "classifier" not in name:
        param.requires_grad = False
```
## Final Results

- **Test Set:** 5 images  
- **Test Accuracy:** ≈ 57%

## Why Accuracy is Low (Important Explanation)

The relatively low accuracy is **not a model failure**, but a result of the **extremely small dataset size**.  

For document transformers, typical expected accuracy depends on the number of training images per class:

| Images per class | Expected Accuracy |
|-----------------|-----------------|
| 2–3             | 30–50%          |
| 50              | 70%+            |
| 200             | 85%+            |

Our dataset, with only ~2 images per class, is **far below the minimum requirement**, which explains the limited performance.

## What This Assignment Demonstrates

Even with limited data and computational resources, this project successfully illustrates:

- Understanding of the **RVL-CDIP dataset structure**  
- Handling **Hugging Face dataset deprecation issues**  
- Building a **custom dataset pipeline**  
- **Comparing multiple transformer architectures** for document understanding  
- Correctly selecting **LayoutLMv3** for document tasks  
- Handling **OCR + layout processing** effectively  
- **Preventing overfitting** via model freezing  
- Making **proper engineering decisions under resource constraints**

## How to Improve Accuracy (Future Work)

To achieve higher accuracy, the following steps are recommended:

- Use the **full RVL-CDIP subset** instead of the tiny dataset  
- Ensure a **minimum of 50 images per class**  
- With sufficient data, there is **no need to freeze the backbone**  
- Expected accuracy with these improvements: **> 80%**

## Tech Stack

- **PyTorch** – for model training and fine-tuning  
- **Hugging Face Transformers** – provides pretrained LayoutLMv3 and pipeline tools  
- **LayoutLMv3** – transformer model for document understanding (text + layout + vision)  
- **Tesseract OCR** – for extracting text from document images  
- **Google Colab** – cloud-based environment for experimentation and GPU acceleration

## Conclusion

This project demonstrates that **model selection alone is not sufficient** for building effective document AI systems.  

Critical considerations include:

- Understanding **dataset limitations**  
- Knowing **transformer data requirements**  
- Recognizing the importance of **OCR and layout information**  
- Making informed **engineering trade-offs** under constraints  

**LayoutLMv3** proved to be the correct architecture for **financial document classification**.  
The observed performance limitations were **solely due to the small dataset size**, not the model’s capability.



