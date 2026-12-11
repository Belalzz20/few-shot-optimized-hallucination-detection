# Few-Shot Optimized Hallucination Detection

A research-oriented framework for hallucination detection in knowledge-grounded question answering (QA), combining a fine-tuned DeBERTa-v3-base verifier with question-aware knowledge summarization.

The framework evaluates whether a candidate answer is supported by the provided evidence or contains unsupported information. It operates independently of the answer-generation model, making it suitable for black-box LLM verification.

This repository contains the implementation, experimental evaluation, and interactive demonstration associated with the graduation project:

**Few-Shot Optimized Framework for Secure Hallucination Detection in Resource-Limited NLP Systems**

## Research Highlights

| Metric | Reported Result |
|---|---:|
| HaluEval-QA Accuracy | 98.48% |
| HaluEval-QA F1-score | 98.49% |
| HotpotQA-Derived Macro-F1 | 79.05% |
| FLAN-T5 Summary Faithfulness | 92.98% |
| Knowledge Context Reduction | 61.05% |
| Verifier-Side Latency Reduction | 39.27% |

The strongest research finding is the improvement in long-context hallucination verification through question-aware evidence compression, rather than input shortening alone.

## Table of Contents

- [Research Paper](#research-paper)
- [Problem Statement](#problem-statement)
- [Research Contributions](#research-contributions)
- [System Architecture](#system-architecture)
- [Methodology](#methodology)
- [Datasets](#datasets)
- [Experimental Results](#experimental-results)
- [Efficiency Analysis](#efficiency-analysis)
- [Application Demo](#application-demo)
- [Technologies Used](#technologies-used)
- [Repository Structure](#repository-structure)
- [Installation and Usage](#installation-and-usage)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Authors](#authors)
- [Citation](#citation)
- [License](#license)

## Research Paper

### Improving Hallucination Detection via Question-Aware Knowledge Summarization

This repository accompanies our research investigating the impact of question-aware knowledge summarization on supervised hallucination detection in knowledge-grounded question answering.

The paper has been accepted for presentation at the **10th International Conference on Information Technology (InCIT 2026)**.

| Information | Details |
|---|---|
| Paper Title | Improving Hallucination Detection via Question-Aware Knowledge Summarization |
| Conference | InCIT 2026 |
| Paper ID | 54 |
| Authors | Abdelrahman Mohamed, Belal Hesham, Ebtesam E. Shemis |
| Institution | October University for Modern Sciences and Arts (MSA) |
| Research Area | Natural Language Processing, Hallucination Detection, LLM Reliability |

**Research Paper:** [Improving_Hallucination_Detection.pdf](./paper/Improving_Hallucination_Detection.pdf)

**Publication Status:** Accepted for presentation at InCIT 2026. Official publication in IEEE Xplore remains subject to the applicable conference and IEEE publication procedures.

The research paper focuses specifically on the supervised hallucination-detection component, question-aware summarization, controlled experiments, and long-context generalization.

The broader graduation project also includes answer-generation components.

## Problem Statement

Large Language Models can generate fluent and convincing answers that are not supported by the available knowledge.

In knowledge-grounded question answering, an answer should be consistent with the supplied evidence rather than relying solely on the model's parametric knowledge.

However, long knowledge passages may contain irrelevant entities, dates, events, and facts that distract the verification model from the information required to evaluate an answer.

This project investigates whether selecting question-relevant evidence through summarization can improve hallucination detection while reducing the amount of information processed by the verifier.

## Research Contributions

The main contributions of this work include:

- A lightweight, supervised hallucination verifier based on fine-tuned DeBERTa-v3-base.
- Question-aware knowledge summarization as an optional evidence preprocessing stage.
- Controlled comparisons between original knowledge, generic summarization, and question-aware summarization.
- Evaluation of BART, PEGASUS, and FLAN-T5 as evidence summarization models.
- Leakage-aware dataset splitting at the original-record level.
- Comparison with alternative transformer backbones and external factual-consistency baselines.
- Evaluation under long-context distribution shift using a HotpotQA-derived benchmark.
- Length-matched truncation experiments to distinguish evidence relevance from input compression.
- Analysis of summary faithfulness, answer preservation, inference efficiency, and remaining verification errors.
- An interactive Streamlit demonstration for answer generation and hallucination verification.

The research contribution is not the introduction of a new transformer architecture or summarization model. It is the controlled investigation of question-focused evidence compression and its effect on supervised hallucination verification.

## System Architecture

The overall graduation-project architecture consists of five main layers.

### Part 1 — Data Preparation, Summarization, and Answer Generation

This part illustrates the dataset preparation process, optional question-aware summarization, and answer-generation configurations.

![System Architecture Part 1](./system-architecture-part-1.png)

### Part 2 — Hallucination Detection and Interactive Application

This part illustrates the DeBERTa-based verification pipeline, supported knowledge representations, and Streamlit application.

![System Architecture Part 2](./system-architecture-part-2.png)

### Architecture Components

| Layer | Purpose |
|---|---|
| Data Layer | Prepare knowledge, questions, and candidate answers for supervised verification |
| Summarization Layer | Compress knowledge passages while retaining question-relevant evidence |
| Generation Layer | Produce candidate answers using different generation configurations |
| Detection Layer | Classify candidate answers as supported or hallucinated |
| Application Layer | Provide interactive access to generation, verification, and model comparison |

The architecture describes the broader graduation project, while the accompanying research paper primarily evaluates the detection and evidence-summarization components.

## Methodology

### 1. Task Formulation

Hallucination detection is formulated as a supervised binary classification task over three inputs:

| Symbol | Description |
|---|---|
| K | Knowledge passage |
| Q | Question |
| A | Candidate answer |

The verifier predicts one of two classes:

| Label | Classification | Description |
|---|---|---|
| 0 | Hallucinated | The answer contradicts or introduces information unsupported by the supplied evidence |
| 1 | Supported | The answer is grounded in the supplied evidence |

The verification decision is relative to the available knowledge passage. A supported prediction does not independently establish that every statement is true in the real world.

### 2. Question-Aware Knowledge Summarization

Instead of simply shortening a knowledge passage, the framework optionally summarizes the passage conditioned on the question.

The objective is to retain evidence relevant to verification while removing distracting information.

```text
Original Knowledge (K) + Question (Q)
                  |
                  v
     Question-Aware Summarization
                  |
                  v
       Summarized Knowledge
                  |
                  v
      Hallucination Verification
```

#### Knowledge Summarization Example

The following illustration demonstrates the intended transformation from an original knowledge passage into a shorter, question-focused representation.

**Associated question:** What anime did Unscandal perform theme music for and is written and illustrated by Jin Kobayashi?

![Question-Aware Knowledge Summarization](./knowledge-summarization.png)

The band name is supplied by the associated question, illustrating the importance of question conditioning when interpreting the example.

This illustration demonstrates the preprocessing concept rather than serving as an independent evaluation of summary faithfulness.

### 3. Summarization Models

The research evaluates three question-aware summarization models.

| Model | Role |
|---|---|
| BART-CNN | Question-aware evidence summarization |
| PEGASUS | Question-aware evidence summarization |
| FLAN-T5 | Instruction-based question-aware evidence summarization |

The experiments also include original knowledge without summarization and generic summarization without question conditioning.

This experimental design helps distinguish the effect of question relevance from simple context compression.

Among the evaluated summarization configurations, FLAN-T5 achieved the strongest reported downstream hallucination-detection performance.

### 4. Answer Generation

The broader graduation project includes answer-generation components that produce candidate answers from knowledge passages and questions.

Generation-related configurations include:

- Zero-shot generation using original knowledge.
- Fine-tuned generation using original knowledge.
- Zero-shot generation using summarized knowledge.
- Fine-tuned generation using summarized knowledge.

Generated answers can subsequently be passed to the hallucination detector for verification.

The detection model remains independent of the answer-generation model and can also evaluate manually supplied answers or previously generated responses.

### 5. Hallucination Detection Model

The core verification model is a fine-tuned **DeBERTa-v3-base** transformer encoder.

The input representation is:

```text
[CLS] Knowledge [SEP] Question [SEP] Candidate Answer [SEP]
```

The original or summarized knowledge passage is used depending on the selected detection configuration.

The input is padded or truncated to a maximum sequence length of 512 tokens.

The final CLS representation is passed to a linear classification head, producing logits for the two verification classes.

Softmax is applied to obtain class probabilities.

The model is optimized using cross-entropy loss.

### Training Configuration

| Parameter | Value |
|---|---|
| Backbone | DeBERTa-v3-base |
| Maximum Sequence Length | 512 |
| Optimizer | AdamW |
| Learning Rate | 2 × 10⁻⁵ |
| Weight Decay | 0.01 |
| Warmup Ratio | 0.05 |
| Training Batch Size | 8 |
| Evaluation Batch Size | 8 |
| Epochs | 2 |
| Train/Test Split | 70/30 |
| Hardware | NVIDIA Tesla T4 |
| Primary Random Seed | 42 |

Additional experiments evaluate stability across random seeds 42, 123, and 999.

### 6. Detection Variants

The interactive application supports four verification configurations:

| Detector Variant | Knowledge Representation |
|---|---|
| Original Knowledge | Original evidence passage |
| BART-Summarized Knowledge | Question-aware BART summary |
| FLAN-T5-Summarized Knowledge | Question-aware FLAN-T5 summary |
| PEGASUS-Summarized Knowledge | Question-aware PEGASUS summary |

These configurations allow the same candidate answer to be evaluated under different knowledge representations.

## Datasets

### HaluEval-QA

HaluEval-QA is the primary supervised hallucination-detection benchmark used in this research.

Each original QA record contains a knowledge passage, question, supported answer, and hallucinated answer.

A representative data structure is:

```json
{
  "knowledge": "...",
  "question": "...",
  "right_answer": "...",
  "hallucinated_answer": "..."
}
```

Each original record is converted into two supervised verification samples:

```text
(K, Q, Correct Answer)      -> Supported (1)
(K, Q, Hallucinated Answer) -> Hallucinated (0)
```

The dataset is split at the original-record level before constructing binary verification samples.

This prevents supported and hallucinated variants derived from the same original record from appearing across different splits.

### Dataset Statistics

| Split | Total Samples | Hallucinated | Supported |
|---|---:|---:|---:|
| Training | 14,000 | 7,000 | 7,000 |
| Testing | 6,000 | 3,000 | 3,000 |
| Total | 20,000 | 10,000 | 10,000 |

The reported leakage analysis confirmed no overlap in questions, knowledge passages, original records, or paired sibling samples between the training and testing splits.

### HotpotQA-Derived Benchmark

A separate HotpotQA-derived benchmark evaluates generalization under long-context distribution shift.

HotpotQA passages are longer and often require reasoning across multiple pieces of evidence, making them useful for evaluating the effectiveness of question-aware evidence compression.

The evaluation benchmark contains:

| Class | Samples |
|---|---:|
| Supported | 989 |
| Hallucinated | 989 |
| Total | 1,978 |

The hallucinated samples are constructed through controlled, type-aware answer substitution.

This benchmark was not used for training the supervised verifier.

It provides a controlled out-of-distribution verification test rather than a comprehensive collection of naturally occurring LLM hallucinations.

## Experimental Results

All results in this section are drawn from the accompanying research paper.

The HaluEval-QA experiments report F1 for the supported class, while the HotpotQA-derived benchmark reports macro-F1.

### 1. Zero-Shot vs. Fine-Tuned Verification

| Method | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Zero-shot NLI DeBERTa | 0.5280 | 0.6042 | 0.1623 | 0.2559 |
| Fine-tuned DeBERTa | 0.9770 | 0.9640 | 0.9910 | 0.9773 |
| **DeBERTa + FLAN-T5** | **0.9848** | **0.9815** | 0.9883 | **0.9849** |

Source: Research Paper, Table VI.

The results demonstrate the importance of task-specific supervised fine-tuning for evidence-based hallucination verification.

### 2. Impact of Knowledge Summarization

| Knowledge Representation | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Original Knowledge | 0.9770 | 0.9640 | 0.9910 | 0.9773 |
| Generic Summarization | 0.9767 | 0.9631 | 0.9913 | 0.9770 |
| Question-Aware BART-CNN | 0.9790 | 0.9666 | 0.9923 | 0.9793 |
| Question-Aware PEGASUS | 0.9782 | 0.9656 | 0.9917 | 0.9785 |
| **Question-Aware FLAN-T5** | **0.9848** | **0.9815** | 0.9883 | **0.9849** |

Source: Research Paper, Table VII.

Question-aware FLAN-T5 summarization achieves the highest reported accuracy and F1-score.

Generic summarization does not improve the baseline, indicating that shortening knowledge passages without considering the question is not necessarily beneficial.

### 3. Comparison with External Baselines

| Method | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Zero-shot NLI DeBERTa | 0.5280 | 0.6042 | 0.1623 | 0.2559 |
| Lexical Exact Match (Original) | 0.8527 | 0.9962 | 0.7080 | 0.8277 |
| Lexical Exact Match (Summarized) | 0.8822 | 0.9948 | 0.7683 | 0.8670 |
| MiniCheck (Original) | 0.7378 | 0.7381 | 0.7378 | 0.7377 |
| MiniCheck (Summarized) | 0.7400 | 0.7487 | 0.7400 | 0.7377 |
| AlignScore (Original) | 0.7708 | 0.7227 | 0.8790 | 0.7932 |
| AlignScore (Summarized) | 0.7928 | 0.7777 | 0.8198 | 0.7982 |
| DeBERTa Verifier (Original) | 0.9770 | 0.9640 | 0.9910 | 0.9773 |
| **DeBERTa + FLAN-T5** | **0.9848** | 0.9815 | 0.9883 | **0.9849** |

Source: Research Paper, Table X.

The proposed task-specific verifier achieves the strongest reported F1-score among the evaluated methods on HaluEval-QA.

These comparisons apply to the reported binary QA verification benchmark and do not imply universal superiority across unrelated factual-consistency tasks.

### 4. Transformer Backbone Comparison

All models in this comparison use question-aware FLAN-T5 summarized knowledge.

| Verifier | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| BERT-base | 0.9322 | 0.9602 | 0.9017 | 0.9300 |
| ELECTRA-base | 0.9412 | 0.9607 | 0.9200 | 0.9399 |
| RoBERTa-base | 0.9625 | 0.9636 | 0.9613 | 0.9625 |
| **DeBERTa-v3-base** | **0.9848** | **0.9815** | **0.9883** | **0.9849** |

Source: Research Paper, Table XI.

The results indicate that the evidence-compression approach can be combined with multiple transformer backbones, with DeBERTa-v3-base achieving the strongest reported performance.

### 5. Long-Context Generalization

The HotpotQA-derived benchmark evaluates whether question-aware summarization improves hallucination detection under distribution shift.

| Knowledge Setting | Avg. Tokens | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Original Knowledge | 1186.30 | 0.5040 | 0.5040 |
| Length-Matched Truncation | 81.94 | 0.5966 | 0.5457 |
| **Question-Aware FLAN-T5** | 81.95 | **0.7917** | **0.7905** |

Source: Research Paper, Tables XVI and XVII.

The most important finding is that question-aware summarization improves macro-F1 from 0.5040 to 0.7905, representing an absolute improvement of 28.65 percentage points.

Length-matched truncation reaches only 0.5457 macro-F1 despite processing approximately the same average number of tokens as summarized knowledge.

This supports the interpretation that relevance-aware evidence selection contributes beyond input shortening alone.

### 6. Summary Faithfulness and Answer Preservation

The FLAN-T5 summaries are evaluated separately to examine the quality of the compressed evidence.

| Metric | Result |
|---|---:|
| Summary Faithfulness (MiniCheck) | 92.98% |
| Answer Preservation Rate | 74.78% |
| Compression Ratio | 0.389 |
| Context Reduction | 61.05% |

Source: Research Paper, Table VIII.

Summary faithfulness and answer preservation measure different properties.

A summary may remain consistent with the original evidence while omitting the exact answer span or information required for verification.

### 7. Training Stability

The FLAN-T5 summarized-knowledge configuration is evaluated across three random seeds.

| Random Seed | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| 42 | 0.9848 | 0.9815 | 0.9883 | 0.9849 |
| 123 | 0.9787 | 0.9674 | 0.9907 | 0.9789 |
| 999 | 0.9787 | 0.9656 | 0.9927 | 0.9790 |
| Mean | 0.9807 | 0.9715 | 0.9906 | 0.9809 |
| Standard Deviation | 0.0035 | 0.0087 | 0.0021 | 0.0035 |

Source: Research Paper, Table V.

The reported results show relatively low variation across the evaluated random seeds.

## Efficiency Analysis

### Verifier-Side Inference Efficiency

Question-aware summarization reduces the amount of evidence processed by the verifier.

| Metric | Original Knowledge | Summarized Knowledge |
|---|---:|---:|
| Average Tokens | 110.95 | 63.25 |
| Inference Latency | 15.99 ms | 9.71 ms |
| Throughput | 62.56 samples/s | 103.02 samples/s |
| GPU Time | 95.91 s | 58.24 s |
| GPU Memory | 2.68 GB | 1.59 GB |

Source: Research Paper, Table XII.

The summarized setting reduces verifier-side inference latency by approximately 39.27% and GPU memory usage by approximately 40.67%.

### End-to-End Processing Cost

Although summarized knowledge improves verifier-side efficiency, generating the summaries introduces additional computational overhead.

The research therefore evaluates different deployment configurations, including online summarization and cached or reused summaries.

Question-aware summarization is particularly attractive when summaries can be generated offline, cached, or reused across multiple candidate answers.

The reported verifier-side speedup should not be interpreted as an equivalent end-to-end latency improvement when summarization is performed online.

## Application Demo

The project includes an interactive Streamlit-based application for knowledge-grounded answer generation and hallucination detection.

### 1. Application Interface

The application provides fields for the knowledge passage, question, and candidate answer, along with dataset-loading functionality and detector configuration options.

![Hallucination Detection Demo Interface](./demo-interface.png)

The interface supports:

- Manual knowledge, question, and answer inputs.
- JSON dataset loading.
- Generated-answer CSV loading.
- Dataset sample selection.
- Loading supported and hallucinated reference answers.
- Candidate answer generation.
- Individual detector selection.
- Multi-model comparison.
- Prediction confidence and class probabilities.

### 2. Single-Model Hallucination Detection

Users can select a detector variant and evaluate a candidate answer against the supplied knowledge.

The following example demonstrates a supported prediction using the FLAN-T5 summarized-knowledge detector.

![Single Model Detection](./single-model-detection.png)

The output includes the predicted class, confidence, and probabilities associated with the supported and hallucinated classes.

### 3. Supported Answer — Model Comparison

Comparison mode evaluates the same candidate answer using all four detector variants.

In the following demonstration, the four configurations classify the candidate answer as supported.

![Supported Answer Model Comparison](./model-comparison.png)

The comparison table displays the prediction, confidence, class probabilities, and decision information for each configuration.

### 4. Hallucinated Answer — Model Comparison

A candidate answer can contain partially correct information while introducing an additional claim that is not supported by the supplied evidence.

The following demonstration shows all four detector variants identifying such an answer as hallucinated.

![Hallucinated Answer Model Comparison](./hallucinated-answer-comparison.png)

This example illustrates that verification considers the relationship between the evidence and the complete candidate answer rather than checking only for matching words or answer fragments.

### 5. Answer Generation

The application also supports generating a candidate answer from the provided knowledge and question.

In this demonstration, the system generates an answer to a question about the date of the Apollo 11 Moon landing.

![Answer Generation](./answer-generation.png)

The generated answer can then be evaluated by the hallucination-detection component.

### 6. Generated Answer Evaluation

The generated candidate answer is passed to the verification configurations using the application comparison mode.

![Generated Answer Evaluation](./generated-answer-evaluation.png)

All four detector variants classify the generated answer in this example as supported.

The application demonstrations represent individual inference examples. Prediction confidence is not equivalent to overall model accuracy, and these examples do not replace the benchmark-level experimental results reported in the research paper.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Verification Model | DeBERTa-v3-base |
| Summarization Models | BART, PEGASUS, FLAN-T5 |
| Alternative Transformer Backbones | BERT, ELECTRA, RoBERTa |
| External Evaluation Methods | MiniCheck, AlignScore |
| Application Interface | Streamlit |
| Datasets | HaluEval-QA, HotpotQA |
| Experimental Hardware | NVIDIA Tesla T4 GPU |
| Version Control | Git, GitHub |

## Repository Structure

The main repository components are organized as follows:

```text
few-shot-optimized-hallucination-detection/
|
├── Experiments/
|   └── Experimental configurations and evaluation artifacts
|
├── generation/
|   └── Answer-generation components
|
├── hallucination_detector/
|   └── Fine-tuned hallucination verification components
|
├── hallucination_detector_zero/
|   └── Zero-shot and baseline detection components
|
├── original_data/
|   └── Dataset and original knowledge resources
|
├── summarization/
|   └── Question-aware summarization components
|
├── paper/
|   └── Improving_Hallucination_Detection.pdf
|
├── system-architecture-part-1.png
├── system-architecture-part-2.png
├── knowledge-summarization.png
├── demo-interface.png
├── single-model-detection.png
├── model-comparison.png
├── hallucinated-answer-comparison.png
├── answer-generation.png
├── generated-answer-evaluation.png
|
└── README.md
```

The individual experiment directories contain the relevant implementation and experimental resources.

## Installation and Usage

### Prerequisites

The main project requirements include:

- Python
- PyTorch
- Hugging Face Transformers
- Streamlit
- Required pretrained model checkpoints
- Relevant dataset files

MiniCheck and AlignScore are additionally required for reproducing the corresponding external baseline or faithfulness evaluations.

A CUDA-compatible GPU is recommended for transformer fine-tuning and computationally intensive experiments.

### Clone the Repository

```bash
git clone https://github.com/Belalzz20/few-shot-optimized-hallucination-detection.git

cd few-shot-optimized-hallucination-detection
```

### Environment Setup

Create an isolated Python environment:

```bash
python -m venv .venv
```

On Windows:

```bash
.venv\Scripts\activate
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

The exact dependency versions, model checkpoints, dataset locations, and execution commands depend on the selected experimental component.

Review the corresponding implementation files before running an experiment or launching the interactive application.

### Interactive Verification Workflow

1. Launch the Streamlit application using its entry-point script.
2. Enter the knowledge passage manually or load a compatible dataset.
3. Provide a question.
4. Insert a supported, hallucinated, manually written, or generated candidate answer.
5. Select the required detector variant.
6. Enable comparison mode when evaluating multiple configurations.
7. Run hallucination detection.
8. Inspect the prediction, confidence, and class probabilities.

## Experimental Design and Reproducibility

The research evaluates the effect of evidence representation through controlled comparisons.

The main experimental settings include:

- Original versus summarized knowledge.
- Generic versus question-aware summarization.
- BART versus PEGASUS versus FLAN-T5.
- Zero-shot NLI versus task-specific supervised fine-tuning.
- Alternative transformer verification backbones.
- External factual-consistency baselines.
- Multiple random seeds.
- Long-context out-of-distribution evaluation.
- Length-matched truncation controls.
- Summary faithfulness and answer preservation.
- Verifier-side and end-to-end efficiency analysis.

The HaluEval-QA experiments use the same held-out evaluation split and reported training configuration to support consistent comparisons.

The evaluation metrics include accuracy, precision, recall, F1-score, macro-F1, inference latency, throughput, GPU memory usage, summary faithfulness, and answer preservation.

## Error Analysis

The research examines remaining verification errors to identify situations in which the proposed approach may fail.

Representative error categories include:

- Temporal reasoning.
- Location confusion.
- Entity confusion.
- Multi-hop and comparative reasoning.
- Subtle evidence mismatches.
- Numerical reasoning.
- Lexical ambiguity.

Answer preservation is also examined because question-aware summarization may remove information required for verification.

These findings indicate that evidence compression can improve verification performance while still introducing challenges when important details or reasoning chains are lost.

## Why This Approach?

The framework addresses several practical challenges in hallucination detection.

| Property | Description |
|---|---|
| Black-Box Compatibility | Verification does not require access to generator hidden states or gradients |
| Generator Independence | Candidate answers can originate from different generation models or external sources |
| Deterministic Verification | The supervised verifier produces a direct classification without repeated answer sampling |
| Evidence Awareness | Verification explicitly considers the supplied knowledge, question, and candidate answer |
| Lightweight Verifier | Uses a single fine-tuned transformer encoder for each verification configuration |
| Question-Aware Compression | Focuses the available context on question-relevant information |
| Long-Context Evaluation | Evaluates robustness beyond the primary in-distribution benchmark |

The optional summarization stage introduces preprocessing overhead, so the overall deployment cost depends on how summaries are generated and reused.

## Practical Applications

Potential applications of the framework include:

- Knowledge-grounded question answering.
- LLM-generated answer verification.
- Post-generation factual-consistency checks.
- Research-oriented hallucination evaluation.
- Document-based question answering.
- Verification components within retrieval-augmented generation systems.
- Evidence-focused AI assistants.
- Resource-aware NLP deployment.

These represent potential integration scenarios rather than claims of production deployment or complete implementation of an external retrieval system.

## Limitations

The current research has several limitations:

1. HaluEval-QA is a controlled and balanced verification benchmark and may not reflect real-world hallucination distributions.

2. The HotpotQA-derived benchmark uses controlled answer substitution, which may differ from naturally generated LLM hallucinations.

3. Question-aware summarization may remove exact answer spans or evidence needed for multi-hop reasoning.

4. Online summarization introduces additional preprocessing latency.

5. The current evaluation focuses on English textual question answering.

6. The DeBERTa verifier uses a maximum sequence length of 512 tokens.

7. Model confidence does not independently establish factual correctness or reliable probability calibration.

8. The current experiments do not establish universal robustness against every hallucination type or deployment environment.

9. The framework is a research prototype rather than a production-ready safety or security system.

## Future Work

Potential research extensions include:

- Evaluation on additional out-of-distribution hallucination benchmarks.
- Evaluation using naturally generated LLM hallucinations.
- Verification under noisy and incomplete evidence.
- Multi-document and retrieval-based verification.
- Adaptive evidence retrieval.
- Answer-preserving summarization objectives.
- Confidence calibration and abstention strategies.
- Automated answer regeneration and verification.
- Improved multi-hop reasoning.
- Further optimization of end-to-end inference efficiency.

## Graduation Project

**Project Title**

Few-Shot Optimized Framework for Secure Hallucination Detection in Resource-Limited NLP Systems

**Institution**

October University for Modern Sciences and Arts (MSA)

Faculty of Computer Science

**Academic Year**

2025 / 2026

The repository brings together the broader graduation-project implementation and the supervised hallucination-detection research evaluated in the accompanying paper.

## Authors

- **Abdelrahman Mohamed**
- **Belal Hesham**
- **Ebtesam E. Shemis**

Computer Science Department

October University for Modern Sciences and Arts (MSA), Egypt.

**GitHub:** [Belalzz20](https://github.com/Belalzz20)

## Citation

If you reference this implementation, experimental methodology, or reported results, please cite the associated research work:

```bibtex
@unpublished{mohamed2026hallucination,
  title  = {Improving Hallucination Detection via
            Question-Aware Knowledge Summarization},
  author = {Mohamed, Abdelrahman and Hesham, Belal
            and Shemis, Ebtesam E.},
  year   = {2026},
  note   = {Accepted for presentation at InCIT 2026}
}
```

The citation will be updated with the official publication details and DOI once they become available and are verified.

## Acknowledgements

This research builds upon publicly available datasets, pretrained transformer models, and factual-consistency evaluation methods developed by the NLP research community.

These include:

- HaluEval
- HotpotQA
- DeBERTa-v3
- BART
- PEGASUS
- FLAN-T5
- BERT
- ELECTRA
- RoBERTa
- MiniCheck
- AlignScore
- Hugging Face Transformers

## License

Copyright (c) 2026 Belal Hesham, Abdelrahman Mohamed, and Ebtesam E. Shemis.

All rights reserved.

This repository is provided for academic and research reference purposes only.

The source code may not be copied, modified, redistributed, sublicensed, or incorporated into other projects without prior written permission from the copyright holders.

Third-party datasets, pretrained models, libraries, and other external components used in this project remain subject to their respective licenses and terms.
