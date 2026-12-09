# Data, models, and attribution

The numerical records in this repository are keyed by question, candidate and split. They contain predictions, scores, folds and evaluation outcomes. The [paper index](reproduction.md) describes exactly which calculations each record supports. The PDF is the authors’ accepted AAAI 2027 manuscript. The diagrams in `paper/` are the figures from that manuscript. [AAAI accepted-version posting policy](https://aaai.org/aaai-publications/request-to-reproduce-copyrighted-materials/)

## Upstream material

| Resource | Role in the experiments |
|---|---|
| [MedQA](https://github.com/jind11/MedQA) | Five-option US MedQA. The official test set contains 1,273 questions. |
| [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Frozen medical candidate generator and base for the medical reward channels. Obtain weights through the original distribution. |
| [Med-PRM](https://github.com/eth-medical-ai-lab/Med-PRM) · [step labels](https://huggingface.co/datasets/dmis-lab/llama-3.1-medprm-reward-training-set) | The paper’s **MedPRM** channel is trained using these public step labels. The separately reported Med-PRM system in Table 4 is the upstream authors’ system. |
| [PubMedQA](https://github.com/pubmedqa/pubmedqa) | Expert-labeled biomedical yes/no/maybe questions, with each question’s abstract available as evidence. |
| [MMLU](https://github.com/hendrycks/test) | Six subjects used for medical and life-science transfer. Exact IDs, folds, and subject names appear in the [transfer materials](../experiments/transfer/README.md). |
| [MATH](https://github.com/hendrycks/math) · [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | MATH training and validation problems, and a separate 500-problem benchmark for testing. |
| [Qwen2.5-Math-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B-Instruct) | Generates the 16 candidates for each mathematics problem. |
| [Qwen2.5-Math-7B-PRM800K](https://huggingface.co/Qwen/Qwen2.5-Math-7B-PRM800K) · [Granite-3.3-8B-Math-PRM-v2](https://huggingface.co/ibm-granite/granite-3.3-8b-math-prm-v2) | Frozen mathematics PRMs. [Exact revisions used in the study](../experiments/transfer/README.md). |

For raw question text, retrieved evidence, or third-party model weights, use the upstream source and its terms. The repository includes neither third-party weights nor the medical evidence corpus. The author-provided code and numeric result files currently have no separately specified open-source license. The paper and third-party resources keep their respective rights and attribution.
