# Graph-Based Text Data Reduction

How much training data can we remove before sentiment classification suffers? This project compares three ways to select Amazon reviews for a PySpark logistic regression pipeline.

**With half the training reviews, graph-based selection achieved 79.62% accuracy, down from 82.12% on the full dataset.** Spark fitting time fell from 27.55 to 9.77 seconds in this run. Stratified random sampling reached 79.42% in 8.97 seconds, making it a competitive, simpler alternative.

[View the notebook](notebooks/Graph_Based_Text_Data_Reduction.ipynb) · [All ten experiments](results/master_comparison.csv) · [Paired statistical tests](results/mcnemar_all_methods_results.csv)

## Results

Every classifier was evaluated on the same 5,000 held-out reviews. Reduction percentages refer to the fraction of the original 20,000 training reviews removed.

| Removed | Reviews kept | GCN + K-Means accuracy | Random accuracy | Centrality accuracy |
|---:|---:|---:|---:|---:|
| 25% | 15,000 | 80.76% | 80.88% | 80.44% |
| 50% | 10,000 | 79.62% | 79.42% | 79.56% |
| 75% | 5,000 | 78.44% | 78.46% | 77.82% |

![Accuracy by reduction level](plots/01_accuracy_comparison.png)

At 50% reduction, graph-based selection classified 10 more reviews correctly than random sampling. At 75%, random sampling classified one more review correctly. No method consistently led across all three sample sizes.

### Statistical comparison

For each sample size, the notebook pairs predictions by review ID and runs an exact McNemar test for each pair of selection methods. None of the nine comparisons reached significance after Holm correction at 0.05. These tests compare selection methods at the same size. They do not establish equivalence or test each method against the full dataset.

### Processing cost

![Spark fitting time by reduction level](plots/04_training_time_comparison.png)

At 50% reduction, the graph-selected subset saved about **17.77 seconds per Spark fit** using the unrounded measurements. For a single fit to save time overall, the added cost of constructing the graph, training the GCN and selecting reviews would need to fall below that saving. The experiment did not measure that total overhead, so the break-even point remains open.

<details>
<summary>View weighted F1 and ROC-AUC plots</summary>

![Weighted F1 by reduction level](plots/02_f1_comparison.png)

![ROC-AUC by reduction level](plots/03_roc_auc_comparison.png)

</details>

## How the experiment works

1. **Prepare the data.** Stream [Amazon Reviews Polarity](https://huggingface.co/datasets/fancyzhx/amazon_polarity) with seed 42. Combine review titles and text, then reserve the external test set before building the graph.
2. **Build a review graph.** Represent training reviews with up to 5,000 TF-IDF features. Find ten nearest neighbors by cosine distance, remove self-loops and nonpositive edges, then make the weighted graph symmetric.
3. **Learn representations.** Reduce the node features to 256 dimensions with Truncated SVD. Train a two-layer graph convolutional network using PyTorch Geometric and extract 128-dimensional hidden embeddings. The internal 70/15/15 node split is separate from the external classifier test set.
4. **Select reviews.** Run MiniBatch K-Means within each sentiment class and choose reviews near cluster centers. Compare against class-matched random sampling and selection by weighted degree, the sum of each node’s edge weights.
5. **Evaluate.** Fit a Spark ML pipeline with tokenization, stop-word removal, TF-IDF and logistic regression on the full training set and each of nine subsets. Record accuracy, weighted precision, recall, F1, ROC-AUC and timings.

## Run in Google Colab

1. Download [the notebook](notebooks/Graph_Based_Text_Data_Reduction.ipynb) and upload it to [Google Colab](https://colab.research.google.com/).
2. Start a fresh runtime with internet access. Leave `RESTORE_GRAPH = False` for a new experiment.
3. Choose **Runtime → Run all**. The notebook installs dependencies, streams the dataset and generates intermediate files under `/content/`. Allow browser downloads to keep the backups.
4. In the final ZIP, open `GRAPH_PROJECT_RESTORED/FINAL_COMPARISON/` for the comparison table, paired tests and plots.

The notebook uses Colab-specific paths and download helpers. [requirements.txt](requirements.txt) lists Python dependencies. A GPU is optional for GCN training. Spark runs locally on the Colab machine, and the nearest-neighbor search uses scikit-learn on CPU.

## Limitations and next experiment

These results come from one sampled dataset and a single local Spark runtime. Timing can vary with hardware, caching and execution order. A follow-up experiment could repeat each run across seeds and dataset sizes, measure selection time separately and determine how many times a subset must be reused to recover its preparation cost.
