# AI_USE.md — Homework 12: GPTQ Quantization and Knowledge Distillation

## 1. Which parts did you use an assistant for, and which did you write yourself?

**Used AI for:** 
- Helping me interpret the assignment requirements and organize the overall workflow.
- Explaining GPTQ, calibration, group-wise 4-bit quantization, inference kernels, knowledge distillation, perplexity, and performance measurements.
- Providing coding assistance for the helper functions, GPTQ quantization and reload process, teacher-logit caching, distillation loss, training loop, parameter sweeps, evaluation tables, confusion matrices, and plots.

**My contribution:** 
- I independently read the assignment and demo notebooks and determined what needed to be implemented.
- I selected Qwen/Qwen2.5-1.5B-Instruct as the GPTQ base model after confirming that no specific model was required.
- I reviewed the code, executed the experiments, checked the outputs, tables, figures, and metrics, and verified that the report accurately reflected the results.

## 2. Give one specific thing it produced that was wrong — paste the wrong output

The setup cell printed library versions with `optimum.__version__`. After installing `optimum==2.3.0` and `gptqmodel==7.10.0` on Colab, the cell crashed:

```
     90 if is_gptqmodel_available():
     91     import gptqmodel, optimum
---> 92     print("gptqmodel   :", gptqmodel.__version__, "| optimum:", optimum.__version__)

AttributeError: module 'optimum' has no attribute '__version__'
```

## 3. How did you find out? What did the failure look like?

The notebook had passed a full local smoke test, but `gptqmodel` was not installed locally, so the `if is_gptqmodel_available():` branch never ran there.
The error appeared only on Colab, on the first run of the setup cell after the install. The traceback stopped the cell before `GPTQ usable` and the
personal parameters were printed. Nothing was wrong with the environment itself: the GPT-QModel banner had already printed `GPT-QModel : 7.10.0`
and torch was still 2.14.1.

## 4. What did you change, and why does your version work?

The line was changed to read the versions from the installed package metadata instead of from a module attribute:

```python
from importlib.metadata import version as pkg_version
print("gptqmodel   :", pkg_version("gptqmodel"), "| optimum:", pkg_version("optimum"))
```

`importlib.metadata.version` reads the version pip recorded when it installed the package, so it works whether or not the module defines
`__version__` (optimum 2.x does not). After the change, the setup cell printed `gptqmodel : 7.10.0 | optimum: 2.3.0` and `GPTQ usable : True`,
and the rest of the notebook ran with no errors. The lesson: a code path that the local smoke test cannot reach (here, anything that needs CUDA plus
gptqmodel) still needs checking on the real environment before relying on it.
