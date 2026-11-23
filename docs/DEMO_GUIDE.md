# BiasFormer demonstration guide

Double-click **Launch_BiasFormer.bat** in the repository root. The launcher checks
the saved model, starts the local application, and opens the browser once it is
ready. Keep the launcher window open; press Ctrl+C there to stop the application.
You can also double-click **Stop_BiasFormer.bat**; it stops only the server whose
project and checkpoint identity match this installed demo.
Predictions run locally. The prepared demonstration needs no network connection
on this computer.

The interface includes real held-out participant examples, live choice/reward
predictions, a controlled feedback-masking comparison, cognitive-bias assessments,
measured evaluation results, architecture and a five-minute walkthrough.

## Five-minute presentation

1. **Problem and purpose, 30 seconds.** Explain that earlier actions and their
   outcomes can influence a person's next choice. BiasFormer combines decision,
   reward and task-specific bias prediction around a shared Transformer.
2. **Live laboratory, 60 seconds.** Pick a sequential-choice example and press Run
   prediction. Explain both option probabilities and the expected immediate
   reward. The current human answer and reward are revealed only after inference;
   they were not supplied to the encoder.
3. **Feedback, 60 seconds.** Press Hide previous reward. Compare the probabilities
   and JS divergence. The intervention changes one earlier chosen reward while
   keeping actions and the current decision fixed. Unchosen feedback may remain.
   A larger change alone is not better performance or causal evidence.
4. **Bias assessment, 60 seconds.** Select confirmation or overconfidence. Explain
   the source of the permitted observations and the operational reference label.
   Intensity has five levels, zero through four. Anchoring and framing remain
   unavailable because valid individual labels are absent.
5. **Evaluation and architecture, 90 seconds.** Open Evaluation and state the
   actual cohort size, held-out participant policy, baselines and measured scores.
   Then show how the common ModernBERT representation feeds the prediction heads.

## Answers to likely questions

**Was this trained on real data?** Yes. The deployed checkpoint uses the pretrained
ModernBERT-base encoder and heads trained on the declared Psych-101 cohort.
The encoder was frozen to make training practical on this machine. The full
integration also supports joint encoder fine-tuning on suitable hardware.

**Why are some biases unavailable?** The dataset does not provide defensible
individual supervision for every proposed bias. Unknown labels are masked rather
than treated as negatives. The interface does not present an untrained output
slot as a validated capability.

**Are the trained bias heads reliable?** Their discrimination is weak in this CPU
cohort: held-out AUROC is 0.000 for confirmation (only seven participants) and
0.440 for overconfidence (64 participants). Both default to the positive class
at the fixed threshold, so accuracy largely reflects class prevalence. Present
these as experimental outputs and a measured limitation, not successful validated
bias detection. The Evaluation page reports AUROC and balanced accuracy.

**How is leakage avoided?** Trials are split by experiment/participant before
sampling. Current answers, current rewards and future trials are excluded from
trial inputs. Bias assessment inputs exclude the measurements used to define the
targets. Confirmation uses permitted observations from a separate task phase.

**What is the reward output?** A scalar estimate of immediate observed reward
under the behavior distribution. It is not an optimal action recommendation,
discounted return or validated counterfactual reward for every option.

**Is this a full-corpus result?** No. This is a defined CPU demonstration cohort,
with its size and profile recorded in the Evaluation page. Small bias test groups
have substantial uncertainty. Historical teammate results use different training
profiles and are not substituted for this checkpoint's results.

**Did it beat every baseline?** No. The repeat-option and repeat-key references
scored 66.7% and 69.8% choice accuracy here, compared with this checkpoint's 60.4%.
Report that result directly. A shared multi-output architecture does not by itself
establish better prediction. The frozen encoder and small training cohort describe
the run; they are not proven explanations for the performance difference.

**Why can repeated predictions be fast?** Identical requests may reuse an
in-memory result from the same checkpoint. The interface labels cached and live
inference separately. No remote model or fabricated prediction fallback is used.

## Reproduce or move the project

Run **Prepare_BiasFormer.bat** once on a new checkout. It installs dependencies,
downloads and verifies the official sources, validates the grammar answer key,
preserves full-cohort splits before selecting the CPU cohort, fits permitted
confirmation labels, trains and evaluates the model, and packages the demo.
This initial preparation needs internet and CPU time. It reuses matching source
downloads, label fits and frozen-feature caches when available.

For another computer, `python scripts/export_demo_zip.py` creates an archive with
source, the trained checkpoint and prepared demonstration examples. Extract it,
run Prepare_BiasFormer.bat to install dependencies and verify the included model,
then use Launch_BiasFormer.bat. The raw 859 MB corpus is not needed to run the
included demonstration. Python 3.10 or later is required; Python 3.13 is the tested
environment. A new machine may need internet to install Python dependencies.

The measured results and training provenance are in `reports/final/results.json`.
The integration commands and objective definitions remain documented in
`person5_integration.md`.
