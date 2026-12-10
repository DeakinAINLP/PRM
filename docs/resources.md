# Data and models

## Released data

| Experiment | Files in this repository |
|---|---|
| MedQA fusion | [Training and test step scores for four PRMs, fold assignments, and fusion outcomes](../experiments/medqa/README.md#files-and-units) |
| PRM design comparisons | [Native candidate scores for nine PRMs, selected candidates and outcomes for 24 fitted pair/seed combinations, and paired teacher-view records](../experiments/design_controls/README.md) |
| PubMedQA, MMLU, and MATH-500 | [Question splits](../experiments/transfer/splits/) and [per-question test outcomes](../experiments/transfer/outcomes/) |

The [reproduction guide](reproduction.md) maps these files to the paper's figures and tables. All three evaluation scripts run on CPU using the released records.

## Model implementations

- [Medical PRMs](../research/medical/README.md) — candidate generation, step labeling, PRM training, and scoring.
- [Fusion](fusion.md) — combine two PRMs at the step or trajectory level. The [three-PRM experiment](../research/multi_prm/README.md) also includes capacity-matched single- and two-PRM controls.
- [Teacher supervision](../research/teacher_scope/README.md) — paired examples showing how much reasoning the labeling teacher and the student can see.
- [Math PRMs](../research/math/README.md) — generate solutions, score them with Qwen and Granite, and train a fuser on their hidden states.

## Upstream datasets and models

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

## Attribution and licensing

The PDF is the authors’ accepted manuscript. The paper and its figures follow [AAAI's publication terms](https://aaai.org/aaai-publications/request-to-reproduce-copyrighted-materials/). Third-party datasets and models retain their upstream licenses. No separate license has been specified for the authors' code or numerical records.
