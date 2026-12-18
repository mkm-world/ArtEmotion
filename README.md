# ArtEmotion-28

**Coursework report by Kayode Makinde**

African Institute of Mathematical Sciences, South Africa

[Read the report](output/pdf/artemotion-semeval.pdf) · [LaTeX source](paper/artemotion-semeval.tex) · [Official task and data](https://github.com/artemotion-28/artemotion-28)

This project investigates how people describe and rate their emotional responses to paintings across languages. It covers all three subtasks of SemEval-2027 Task 12. The report uses the shared task's system-paper format. Its results come from the public development split and cross-validation within the training split.

## Experiments and results

| Subtask | Question | Main development result |
| --- | --- | --- |
| 1. Caption emotion | Which of eight emotions does a caption express, and does the image help? | Fine-tuned XLM-R scored **0.5400 macro-F1** using captions alone. A LaBSE–CLIP fusion run recorded **0.549** in the project presentation. A matched text and image-swap comparison is still pending. |
| 2. Sentiment from revealed votes | What share of a target language group responds positively when other groups' votes are available? | The CLIP-based model reached **0.7180 bits per annotator**, compared with **0.7954** for the organizers' blend. XGBoost reached **0.7110** on development. The CLIP-based model performed best in painting-grouped cross-validation. |
| 3. Image-only sentiment | Given only a painting and a language, how does predicted positivity vary across groups? | The SigLIP 2–CLIP blend selected in cross-validation reached **0.4980 cultural contrast** on development. Standalone SigLIP 2 reached **0.4989** on the same split. |

Higher macro-F1 and cultural contrast are better. Lower log loss is better. ST3 cultural contrast averages the correlation between predicted and observed positive shares across languages for each painting.

## Browse the project

| Area | Start here |
| --- | --- |
| ST1 caption and image classification | [Extract image and text features](ST1_Embeddings.ipynb), [compare classifiers and fusion](ST1_Classifier_and_Fusion_Experiments.ipynb), or [fine-tune XLM-R](ST1_XLMR_Text_Finetuning.ipynb) and [score its saved checkpoint](ST1_XLMR_Inference_Only.ipynb). The [LaBSE training](ST1_LaBSE_Text_Convergence.ipynb) and [XGBoost tuning](ST1_XGBoost_Optuna.ipynb) notebooks cover additional configurations. |
| ST2 sentiment from votes | [Baseline](ST2_Stage0_Baselines.ipynb), [artwork and language effects](ST2_Stage1_Bias_Only.ipynb), [pooled votes](ST2_Stage2_Pooled_Logit.ipynb), [matrix factorization](ST2_Stage3_4_Matrix_Factorization.ipynb), [CLIP image prior](ST2_Stage5_CLIP_Image_Prior.ipynb), and [XGBoost](ST2_Optional_GBM_Stacker.ipynb). |
| ST3 image-only sentiment | [Frozen image encoders](ST3_Frozen_Vision_Experiments.ipynb), [painting-grouped model comparisons](ST3_Grouped_CV_Experiments.ipynb), [fine-tuning and emotion transfer](ST3_SigLIP2_Finetuning.ipynb), [learning-rate comparison](ST3_SigLIP2_LR_Sweep.ipynb), [training with low-vote pairs](ST3_SigLIP2_Low_Vote_Transfer.ipynb), and [model blends](ST3_Blend_Comparison.ipynb). |
| Result records | [ST2 development](st2_gbm_results/dev_comparison.csv) and [cross-validation](st2_gbm_results/cv_comparison.csv), [ST3 CLIP baseline](st3_clip_results/dev_scores.json), and [ST3 contrast experiments](st3_contrast_results/oof_scores.csv). Table 4 of the report uses the saved outputs in the ST3 low-vote and blend notebooks. |
| Additional ST2 comparisons | [Alternate image encoders](st2_vision_prior_results/cv_scorecard.csv), [artist-grouped validation](st2_artist_grouped_results/cv_scorecard.csv), and [masked emotion prediction](st2_masked_emotion_results/cv_scorecard.csv). |

## Reproduce the experiments

1. Use the [pinned ArtEmotion-28 data revision](https://github.com/artemotion-28/artemotion-28/tree/290e1979614985eb0338084616b00beabce637e7). The notebook setup cells download the public inputs or show where to point to an existing copy. Data and artwork access follow the [organizers' terms](https://github.com/artemotion-28/artemotion-28#license).
2. For the CPU notebooks, install Jupyter, NumPy, pandas, SciPy, scikit-learn, and XGBoost. Use a GPU runtime for feature extraction and encoder fine-tuning. The GPU notebooks specify their model dependencies and checkpoint settings.
3. For **ST1**, run the feature notebook before the frozen classifier comparisons. The text-only fine-tuning notebook can load the official caption data directly. Its inference notebook requires the checkpoint and training configuration produced by fine-tuning.
4. For **ST2**, run the notebooks in the order in the table, from baselines through XGBoost. Later notebooks read earlier prediction exports. Run [CLIP feature extraction](ST2_CLIP_Image_Embeddings.ipynb) before fitting the image-prior model, and set its `EMBEDDING_DIR` to the cache directory if it is stored elsewhere.
5. For **ST3**, run the frozen-encoder notebook to create the image features, then run the low-vote notebook before the blend comparison. The blend comparison reads the saved fold assignments and predictions from the low-vote run.

Keep each experiment's generated outputs in its configured results directory. The repository includes aggregate score tables and selected notebook outputs. The notebooks regenerate local data copies, feature caches, per-example predictions, and submission archives as needed.

## Build the report

With a LaTeX installation and `latexmk`, run from the repository root.

```sh
cd paper
latexmk -pdf artemotion-semeval.tex
```

The report uses the [official ACL style files](https://github.com/acl-org/acl-style-files) and follows the [SemEval system-paper requirements](https://semeval.github.io/paper-requirements.html).
