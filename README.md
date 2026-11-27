# Detecting LLM-Generated Text in Academia

**Machine Learning | Natural Language Processing | Academic Project**

## Overview

In this project, we explored how effectively can traditional machine learning models distinguish between human-written and AI-generated academic essays, by evaluating different classification algorithms and text preprocessing techniques on a dataset containing human-written and AI-generated essays.

We experimented with five machine learning models and multiple tokenization strategies, using TF-IDF to represent text features. Our experiments identified a Support Vector Classifier (SVC) combined with Tweet Tokenization as the best-performing configuration on our evaluation dataset.

The selected model was integrated into a Python command-line application that accepts text files and generates predictions.

## Methodology

The project involved:

- **Data Preparation:** Cleaning and preprocessing human-written and AI-generated essays.
- **Feature Extraction:** TF-IDF vectorization and different tokenization strategies.
- **Model Comparison:** Evaluating Multinomial Naïve Bayes, Decision Trees, Multi-Layer Perceptrons, Support Vector Classifiers, and Logistic Regression.
- **Evaluation:** Comparing model performance using accuracy, precision, recall, F1-score, and ROC-AUC.
- **Application:** Building a Python CLI for testing the selected trained classifier.

## Results

The original experiments identified SVC with Tweet Tokenization as the strongest configuration, achieving approximately **99% accuracy and F1-score** on the held-out evaluation dataset.

These results reflect the original coursework experiments and have not been independently validated on newer language models or different writing domains.

## Running the Application

**Requirements:** Python 3.12 and compatible dependencies, including scikit-learn 1.6.1.

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the detector:

```bash
python AITextDetector.py examples/essay.txt
```

The application returns a predicted class (Human or AI-Generated) with a model-estimated probability.

## Research Report

The project report and experimental notebook are available in the docs/ and notebooks/ directories. This report was prepared as part of a collaborative university course project and is included for reference.

## Limitations

The model was evaluated on a specific dataset of academic writing and may not generalize to different text domains, newer LLMs, or heavily edited content.

Predictions are experimental and should not be treated as definitive evidence of AI authorship or used alone to make academic integrity decisions.

## Project Context

Developed collaboratively as part of CPSC473 at the University of Northern British Columbia.